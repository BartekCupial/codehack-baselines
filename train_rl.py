import json
import logging
import os
import shutil
import time
from datetime import datetime

import hydra
import ray
import torch
from omegaconf import DictConfig, OmegaConf
from peft import PeftModel
from tensorboardX import SummaryWriter
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

from codehack_baselines.agents import AgentFactory
from codehack_baselines.inference.backend import LLMBackend
from codehack_baselines.rollout_orchestrator import RolloutCoordinator
from codehack_baselines.trainers.ppo_trainer import PPOTrainer
from codehack_baselines.utils.ray import ModelGroup, create_pg, setup_ray
from codehack_baselines.utils.slurm import save_slurm_job_info
from codehack_baselines.utils.stats_tracker import StatsTracker
from codehack_baselines.utils.wandb_utils import finish_wandb, init_wandb

log = logging.getLogger(__name__)


def publish_latest_step(lora_dir: str, step_dir: str) -> str:
    """
    Atomically publish a fully prepared step directory as `lora/latest`.
    """
    os.makedirs(lora_dir, exist_ok=True)
    latest_path = os.path.join(lora_dir, "latest")
    tmp_link = os.path.join(lora_dir, f".latest.tmp.{os.getpid()}")
    relative_target = os.path.relpath(step_dir, lora_dir)

    if os.path.lexists(tmp_link):
        os.unlink(tmp_link)
    os.symlink(relative_target, tmp_link)

    os.replace(tmp_link, latest_path)
    return latest_path


def get_published_step_dir(lora_dir: str) -> str | None:
    latest_path = os.path.join(lora_dir, "latest")
    if not os.path.islink(latest_path):
        return None
    resolved_path = os.path.realpath(latest_path)
    if os.path.isdir(resolved_path):
        return resolved_path
    return None


def remove_step_recovery_state(step_dir: str) -> None:
    """
    Remove heavyweight resumable state from an old step directory while
    leaving the LoRA adapter snapshot intact.
    """
    for path in (
        os.path.join(step_dir, "policy_engine_recovery"),
        os.path.join(step_dir, "value_engine_recovery"),
        os.path.join(step_dir, "training_state.json"),
        os.path.join(step_dir, ".policy_engine_recovery_tmp"),
        os.path.join(step_dir, ".value_engine_recovery_tmp"),
        os.path.join(step_dir, "training_state.json.tmp"),
    ):
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.lexists(path):
            os.unlink(path)


def should_save_full_state(epoch: int, interval: int) -> bool:
    return interval > 0 and (epoch + 1) % interval == 0


def resolve_resume_paths(config: DictConfig):
    """
    Resolve and validate optional resume directory paths.

    Expected input:
      train.resume_from_checkpoint: path to `<run_dir>/lora/latest`
    """
    resume_from_checkpoint = config.train.get("resume_from_checkpoint", None)
    if not resume_from_checkpoint:
        return None, None, None

    latest_dir = os.path.abspath(resume_from_checkpoint)
    if not os.path.isdir(latest_dir):
        raise FileNotFoundError(f"Resume checkpoint directory not found: {latest_dir}")
    policy_adapter_path = os.path.join(latest_dir, "policy_adapter")
    if not os.path.isdir(policy_adapter_path):
        raise FileNotFoundError(f"Policy LoRA adapter not found for vLLM init: {policy_adapter_path}")

    run_dir = os.path.dirname(os.path.dirname(latest_dir))
    return latest_dir, policy_adapter_path, run_dir


def load_driver_training_state(latest_dir: str):
    """
    Load driver-side training progress that is not part of model checkpoints.
    """
    state_path = os.path.join(latest_dir, "training_state.json")
    if not os.path.isfile(state_path):
        return None

    with open(state_path, "r") as f:
        return json.load(f)


def save_driver_training_state(latest_dir: str, state: dict) -> None:
    """
    Persist driver-side training progress for crash recovery.
    """
    os.makedirs(latest_dir, exist_ok=True)
    state_path = os.path.join(latest_dir, "training_state.json")
    tmp_path = f"{state_path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(state, f)
    os.replace(tmp_path, state_path)


def maybe_prepare_merged_init_model(config: DictConfig) -> None:
    """If `lora.init_path` is set, merge it into a new base model for this run."""
    init_lora_path = config.lora.get("init_path", None)
    if not init_lora_path:
        return

    if not config.lora.enabled:
        log.warning("Ignoring lora.init_path because lora.enabled is False.")
        return

    init_lora_path = os.path.abspath(init_lora_path)
    # Usually init path points to .../step_x/policy_adapter; store merged model in .../step_x/merged_model
    if os.path.basename(init_lora_path) == "policy_adapter":
        merge_parent_dir = os.path.dirname(init_lora_path)
    else:
        raise ValueError(f"Invalid init_lora_path: {init_lora_path}")
    merged_model_dir = os.path.join(merge_parent_dir, "merged_model")

    def save_text_and_processor_artifacts(model_id: str, output_dir: str) -> None:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.save_pretrained(output_dir)

        # Multimodal checkpoints such as Gemma 3 need processor metadata.
        try:
            processor = AutoProcessor.from_pretrained(model_id)
        except (OSError, ValueError):
            processor = None
        else:
            processor.save_pretrained(output_dir)
            del processor

        del tokenizer

    existing_merged_model = os.path.isfile(os.path.join(merged_model_dir, "config.json"))
    if existing_merged_model:
        log.info(f"Found existing merged init model at {merged_model_dir}; skipping merge.")
    else:
        os.makedirs(merged_model_dir, exist_ok=True)

        log.info(f"Merging SFT LoRA adapter from {init_lora_path} into base model {config.model.agent_model_id}")
        base_model = AutoModelForCausalLM.from_pretrained(
            config.model.agent_model_id, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        )
        merged_model = PeftModel.from_pretrained(base_model, init_lora_path, adapter_name="policy_adapter")
        merged_model = merged_model.merge_and_unload()
        merged_model.save_pretrained(merged_model_dir)
        del merged_model, base_model

    save_text_and_processor_artifacts(config.model.agent_model_id, merged_model_dir)
    torch.cuda.empty_cache()

    if config.train.shared_policy_value_model and config.model.reward_model_id == config.model.agent_model_id:
        config.model.reward_model_id = merged_model_dir

    # Use merged weights as the new base everywhere.
    config.model.agent_model_id = merged_model_dir
    config.vllm.pretrain = merged_model_dir

    log.info(f"Using merged model as RL init base: {merged_model_dir}")


@hydra.main(config_path="codehack_baselines/configs", config_name="config", version_base="1.4")
def main(config: DictConfig):
    config.exp_manager.n_rollouts = config.train.local_rollout_batch_size * sum(config.ray.trainer_num_gpus_per_node)
    time_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    init_wandb(config, time_stamp)
    setup_ray()

    resume_latest_dir, resume_policy_adapter_path, resume_run_dir = resolve_resume_paths(config)

    config.exp_manager.output_dir = os.path.join(config.exp_manager.output_dir, config.common.experiment, time_stamp)

    # Save omega config to output directory
    os.makedirs(config.exp_manager.output_dir, exist_ok=True)
    with open(os.path.join(config.exp_manager.output_dir, "config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(config, resolve=True))
    save_slurm_job_info(config.exp_manager.output_dir)

    lora_dir = os.path.join(config.exp_manager.output_dir, "lora")

    if resume_latest_dir is None:
        maybe_prepare_merged_init_model(config)
    else:
        log.info("Skipping lora.init_path merge because train.resume_from_checkpoint is set.")

    llm_backend = LLMBackend(config)
    agent_factory = AgentFactory(llm_backend, config)

    # Initialize the rollout coordinator as a Ray actor.
    rollout_coordinator = RolloutCoordinator.remote(agent_factory, config)

    summary_dir = os.path.join(config.exp_manager.output_dir, "summary")
    writer = SummaryWriter(summary_dir, flush_secs=config.exp_manager.flush_summaries_interval)
    tracker = StatsTracker(config, writer)

    # create the model and optimizer
    pg = create_pg(config)
    ray.get(pg.ready())

    # Compute total number of training steps
    num_mini_batches_per_epoch = (
        config.train.local_rollout_batch_size
        * config.exp_manager.steps_per_rollout
        // config.train.local_mini_batch_size
    )
    num_grad_steps_per_train_iter = config.train.num_train_epochs * num_mini_batches_per_epoch
    total_grad_steps = num_grad_steps_per_train_iter * config.train.num_training_steps

    inits = []
    policy_group = ModelGroup(pg, PPOTrainer, config.ray.trainer_num_gpus_per_node, config, total_grad_steps)
    inits.extend(model.from_pretrained.remote() for model in policy_group.models)
    ray.get(inits)
    log.info("======== all models initialized =========")

    start_epoch = 0

    agent_steps_collected = 0
    agent_steps_consumed = 0

    env_steps_collected = 0
    env_steps_consumed = 0

    total_output_tokens = 0
    total_input_tokens = 0
    if resume_latest_dir is not None:
        resume_refs = [model.load_latest_checkpoint.remote(resume_latest_dir) for model in policy_group.models]
        _ = ray.get(resume_refs)
        driver_state = load_driver_training_state(resume_latest_dir)
        if driver_state is None:
            raise FileNotFoundError(
                f"Resume directory {resume_latest_dir} has DeepSpeed recovery state "
                f"but no training_state.json. Refusing to silently restart from epoch 0 "
                f"against an already-trained model."
            )
        start_epoch = int(driver_state["epoch"])
        agent_steps_collected = int(driver_state.get("agent_steps_collected", 0))
        agent_steps_consumed = int(driver_state.get("agent_steps_consumed", 0))
        env_steps_collected = int(driver_state.get("env_steps_collected", 0))
        env_steps_consumed = int(driver_state.get("env_steps_consumed", 0))
        total_output_tokens = int(driver_state["total_output_tokens"])
        total_input_tokens = int(driver_state["total_input_tokens"])
        tracker.load_state_dict(driver_state["stats_tracker_state"])
        llm_backend.update_lora(resume_policy_adapter_path)
        log.info(
            "Resumed state: "
            f"epoch={start_epoch}, agent_steps={agent_steps_consumed}, "
            f"input_tokens={total_input_tokens}, output_tokens={total_output_tokens}, "
            f"agent_steps_collected={agent_steps_collected}, agent_steps_consumed={agent_steps_consumed}, "
            f"env_steps_collected={env_steps_collected}, env_steps_consumed={env_steps_consumed}"
        )

    start = time.time()

    # Collect initial data before starting the training loop
    log.info(f"Collecting initial data batch with {config.exp_manager.n_rollouts} rollouts")
    data, episode_stats, collected_env_steps = ray.get(
        rollout_coordinator.collect.remote(config.exp_manager.n_rollouts)
    )
    agent_steps_collected += sum([len(r) - 1 for r in data])
    env_steps_collected += collected_env_steps
    tracker.log_episode_stats(
        episode_stats,
        agent_steps_consumed,
        "agent_steps_consumed",
        extra_stats={
            "agent_steps_collected": agent_steps_collected,
            "env_steps_collected": env_steps_collected,
            "env_steps_consumed": env_steps_consumed,
            "global_step": agent_steps_consumed,
        },
    )
    log.info("Initial data collection complete")

    # Start the training loop with data collection already in progress
    for epoch in range(start_epoch, config.train.num_training_steps):
        # Start collecting data for the next epoch in parallel
        if not config.train.on_policy:
            rollout_future = rollout_coordinator.collect.remote(config.exp_manager.n_rollouts)

        log.info(f"Training epoch {epoch}")
        # Train with current data while collecting next data
        result_refs = []
        for policy_model in policy_group.models:
            result_refs.append(policy_model.train.remote(data))
        results = ray.get(result_refs)

        steps_consumed = sum([len(r) - 1 for r in data])
        agent_steps_consumed += steps_consumed
        env_steps_consumed += collected_env_steps

        # save lora adapter
        save_refs = [model.save_lora.remote(lora_dir) for model in policy_group.models]
        lora_paths = ray.get(save_refs)
        lora_path = lora_paths[0]  # All return the same path, use rank 0's result
        step_dir = os.path.dirname(lora_path)
        llm_backend.update_lora(lora_path)

        # Update step counts
        total_input_tokens += sum([len(step[0]) for rollout in data for step in rollout])
        total_output_tokens += sum([len(step[1]) for rollout in data for step in rollout])

        if should_save_full_state(epoch, config.train.full_state_save_interval):
            previous_latest_step_dir = get_published_step_dir(lora_dir)
            save_recovery_refs = [model.save_recovery_checkpoint.remote(step_dir) for model in policy_group.models]
            ray.get(save_recovery_refs)
            save_driver_training_state(
                step_dir,
                {
                    "epoch": epoch + 1,
                    "agent_steps_collected": agent_steps_collected,
                    "agent_steps_consumed": agent_steps_consumed,
                    "env_steps_collected": env_steps_collected,
                    "env_steps_consumed": env_steps_consumed,
                    "total_output_tokens": total_output_tokens,
                    "total_input_tokens": total_input_tokens,
                    "stats_tracker_state": tracker.state_dict(),
                },
            )
            publish_latest_step(lora_dir, step_dir)
            if previous_latest_step_dir is not None and os.path.realpath(previous_latest_step_dir) != os.path.realpath(
                step_dir
            ):
                remove_step_recovery_state(previous_latest_step_dir)

        log.info(f"FPS: {steps_consumed / (time.time() - start):.2f}")
        epoch_stats = {
            "fps": steps_consumed / (time.time() - start),
            "epoch": epoch,
            "total_output_tokens": total_output_tokens,
            "total_input_tokens": total_input_tokens,
            "episodes_collected": tracker.episodes_collected,
        }
        tracker.log_stats(
            {**results[0], **epoch_stats},
            agent_steps_consumed,
            "agent_steps_consumed",
            extra_stats={
                "agent_steps_collected": agent_steps_collected,
                "env_steps_collected": env_steps_collected,
                "env_steps_consumed": env_steps_consumed,
                "global_step": agent_steps_consumed,
            },
        )
        start = time.time()

        # Wait for the next batch of data to be ready
        log.info("Waiting for next data batch...")
        if config.train.on_policy:
            rollout_future = rollout_coordinator.collect.remote(config.exp_manager.n_rollouts)
        data, episode_stats, collected_env_steps = ray.get(rollout_future)
        agent_steps_collected += sum([len(r) - 1 for r in data])
        env_steps_collected += collected_env_steps
        tracker.log_episode_stats(
            episode_stats,
            agent_steps_consumed,
            "agent_steps_consumed",
            extra_stats={
                "agent_steps_collected": agent_steps_collected,
                "env_steps_collected": env_steps_collected,
                "env_steps_consumed": env_steps_consumed,
                "global_step": agent_steps_consumed,
            },
        )
        log.info(f"Next data batch ready with {len(data)} trajectories")

    finish_wandb(config)


if __name__ == "__main__":
    main()
