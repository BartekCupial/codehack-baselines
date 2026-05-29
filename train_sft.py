import glob
import json
import logging
import os
import time
from datetime import datetime

import hydra
import numpy as np
import ray
from datasets import load_dataset
from omegaconf import DictConfig, OmegaConf
from tensorboardX import SummaryWriter
from transformers import AutoTokenizer

from codehack_baselines.agents import AgentFactory
from codehack_baselines.inference.backend import LLMBackend
from codehack_baselines.rollout_orchestrator import RolloutCoordinator
from codehack_baselines.trainers.sft_trainer import SFTTrainer
from codehack_baselines.utils.ray import ModelGroup, create_pg, setup_ray
from codehack_baselines.utils.slurm import save_slurm_job_info
from codehack_baselines.utils.stats_tracker import StatsTracker, aggregate_numeric_episode_stats
from codehack_baselines.utils.wandb_utils import finish_wandb, init_wandb

log = logging.getLogger(__name__)


def maybe_simplify_input_prompt(messages: list):
    if type(messages[0]["content"]) is str:
        return messages
    else:
        prompt_msgs = []
        for m in messages:
            # Flatten OpenAI content types into plain string
            content = ""
            for c in m["content"]:
                # Only support text for now; extend if you want image input etc.
                if c["type"] == "text":
                    content += c.get("text", "")
            prompt_msgs.append({"role": m["role"], "content": content})

        return prompt_msgs


def maybe_simplify_input_prompts(input_prompts: list) -> list:
    new_input_prompts = []
    for prompt in input_prompts:
        new_input_prompts.append(maybe_simplify_input_prompt(prompt))
    return new_input_prompts


def eval_model(rollout_coordinator: RolloutCoordinator, samples_trained: int):
    log.info(f"Evaluating at {samples_trained} samples trained...")
    eval_future = rollout_coordinator.run_evaluation.remote(samples_trained)
    return eval_future


def maybe_update_best_metrics(best_metrics, best_to_step, eval_stats, eval_global_step, lora_dir):
    # first average the eval stats
    avg_eval_stats = {
        "reward": np.mean([stat["reward"] for stat in eval_stats]),
        "progression": np.mean([stat["progression"] for stat in eval_stats]),
        "max_dlvl": np.mean([stat["max_dlvl"] for stat in eval_stats]),
    }

    if best_metrics is None:
        best_metrics = avg_eval_stats
    else:
        if avg_eval_stats["reward"] > best_metrics["reward"]:
            best_metrics["reward"] = avg_eval_stats["reward"]
            best_to_step["reward"] = eval_global_step

        if avg_eval_stats["progression"] > best_metrics["progression"]:
            best_metrics["progression"] = avg_eval_stats["progression"]
            best_to_step["progression"] = eval_global_step

        if avg_eval_stats["max_dlvl"] > best_metrics["max_dlvl"]:
            best_metrics["max_dlvl"] = avg_eval_stats["max_dlvl"]
            best_to_step["max_dlvl"] = eval_global_step

        # write to json file
        with open(os.path.join(lora_dir, "best_to_step.json"), "w") as f:
            json.dump(best_to_step, f)

    return best_metrics


def load_sft_dataset(data_path: str, tokenizer: AutoTokenizer, num_proc: int = 4):
    """
    Load parquet files from a directory or HuggingFace Hub and tokenize.

    Args:
        data_path: Path to directory containing parquet files, or HuggingFace dataset ID
        tokenizer: Tokenizer to encode observations and actions
        num_proc: Number of processes for parallel tokenization

    Returns:
        HuggingFace Dataset with tokenized obs/act pairs
    """
    # Load dataset from local path or Hub
    if os.path.isdir(data_path):
        parquet_files = glob.glob(os.path.join(data_path, "**/*.parquet"), recursive=True)
        if not parquet_files:
            raise ValueError(f"No parquet files found in {data_path}")
        dataset = load_dataset("parquet", data_files=parquet_files, split="train")
    else:
        dataset = load_dataset(data_path, split="train")

    log.info(f"Loaded dataset with {len(dataset)} samples")

    # Tokenize the dataset
    def tokenize_fn(examples):
        input_prompts = examples["input_prompts"]
        input_prompts = maybe_simplify_input_prompts(input_prompts)
        actions = examples["agent_output_texts_without_thinking"]

        obs_token_ids = tokenizer.apply_chat_template(
            input_prompts,
            add_special_tokens=False,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        act_token_ids = tokenizer(
            actions,
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]

        # Append EOS token to each action sequence
        act_token_ids = [ids + [tokenizer.eos_token_id] for ids in act_token_ids]

        # NOTE: sanity check comparison with full tokenization
        # prompt_texts = tokenizer.apply_chat_template(
        #     input_prompts, tokenize=False, add_generation_prompt=True, enable_thinking=False
        # )
        # full_texts = [prompt_text + action + tokenizer.eos_token for prompt_text, action in zip(prompt_texts, actions)]
        # tokenized_full_texts = tokenizer(full_texts, add_special_tokens=False)
        # tokenized_prompts = tokenizer(prompt_texts, add_special_tokens=False)
        # breakpoint()
        # for i in range(len(full_texts)):
        #     assert tokenized_full_texts['input_ids'][i] == obs_token_ids[i] + act_token_ids[i]
        #     assert tokenized_prompts['input_ids'][i] == obs_token_ids[i]

        return {
            "obs_token_ids": obs_token_ids,
            "act_token_ids": act_token_ids,
        }

    # Apply tokenization with parallel processing
    dataset = dataset.map(
        tokenize_fn,
        batched=True,
        num_proc=num_proc,
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset",
    )

    log.info(f"Tokenized dataset with {len(dataset)} samples")

    return dataset


def batch_to_tuples(batch: dict) -> list:
    """Convert a HuggingFace batch dict to list of tuples expected by train()."""
    batch_size = len(batch["obs_token_ids"])
    return [
        (
            batch["obs_token_ids"][i],
            batch["act_token_ids"][i],
        )
        for i in range(batch_size)
    ]


@hydra.main(config_path="codehack_baselines/configs", config_name="config", version_base="1.4")
def main(config: DictConfig):
    time_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    init_wandb(config, time_stamp)
    setup_ray()

    config.exp_manager.output_dir = os.path.join(config.exp_manager.output_dir, config.common.experiment, time_stamp)

    # Save omega config to output directory
    os.makedirs(config.exp_manager.output_dir, exist_ok=True)
    with open(os.path.join(config.exp_manager.output_dir, "config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(config, resolve=True))
    save_slurm_job_info(config.exp_manager.output_dir)

    lora_dir = os.path.join(config.exp_manager.output_dir, "lora")
    llm_backend = LLMBackend(config)
    agent_factory = AgentFactory(llm_backend, config)

    # Initialize the rollout coordinator as a Ray actor.
    rollout_coordinator = RolloutCoordinator.remote(agent_factory, config)

    summary_dir = os.path.join(config.exp_manager.output_dir, "summary")
    writer = SummaryWriter(summary_dir, flush_secs=config.exp_manager.flush_summaries_interval)
    tracker = StatsTracker(config, writer)

    # Create your SFT trainer ModelGroup
    pg = create_pg(config)
    ray.get(pg.ready())

    # Load and tokenize dataset
    tokenizer = AutoTokenizer.from_pretrained(config.model.agent_model_id)
    dataset = load_sft_dataset(
        data_path=config.train.sft_train_data,
        tokenizer=tokenizer,
        num_proc=4,
    )

    batch_size = config.train.local_mini_batch_size * sum(config.ray.trainer_num_gpus_per_node) * config.train.log_freq

    dropped = len(dataset) % batch_size
    if dropped > 0:
        log.info(
            f"WARNING: {dropped} samples will be dropped each epoch due to batch size not being a multiple of the dataset size"
        )

    # Compute total number of training steps
    batches_per_epoch = len(dataset) // batch_size
    updates_per_batch = config.train.log_freq
    total_grad_steps = config.train.num_train_epochs * batches_per_epoch * updates_per_batch

    policy_group = ModelGroup(pg, SFTTrainer, config.ray.trainer_num_gpus_per_node, config, total_grad_steps)

    # Load model weights
    inits = [model.from_pretrained.remote() for model in policy_group.models]
    ray.get(inits)
    log.info("======== all models initialized =========")

    # Tracking variables for stats
    samples_trained = 0
    global_step = 0
    start = time.time()
    last_eval_samples = 0
    eval_freq = config.train.eval_freq

    # Start initial evaluation
    eval_future = eval_model(rollout_coordinator, samples_trained)
    eval_global_step = 0

    best_metrics = None
    best_to_step = {
        "reward": 0,
        "progression": 0,
        "max_dlvl": 0,
    }

    # Training loop over epochs
    for epoch in range(config.train.num_train_epochs):
        log.info(f"Starting epoch {epoch}...")

        # Shuffle dataset at the start of each epoch
        shuffled_dataset = dataset.shuffle(seed=epoch)

        dataset_iterator = shuffled_dataset.iter(batch_size=batch_size, drop_last_batch=True)
        for batch_idx, batch in enumerate(dataset_iterator):
            # Convert batch dict to list of tuples
            train_batch = batch_to_tuples(batch)

            # Train on current batch
            num_samples_per_trainer_gpu = len(train_batch) // len(policy_group.models)
            assert num_samples_per_trainer_gpu * len(policy_group.models) == len(
                train_batch
            ), "Number of samples per trainer gpu is not a multiple of the number of trainer gpus"
            result_refs = []
            for policy_idx, policy_model in enumerate(policy_group.models):
                start_idx = num_samples_per_trainer_gpu * policy_idx
                end_idx = num_samples_per_trainer_gpu * (policy_idx + 1)
                result_refs.append(policy_model.train.remote(train_batch[start_idx:end_idx]))
            results = ray.get(result_refs)

            samples_trained += len(train_batch)

            # Log metrics from training
            tracker.log_stats(
                results[0], samples_trained, "samples_trained", extra_stats={"global_step": samples_trained}
            )

            # Update step counts
            global_step += 1

            epoch_stats = {
                "fps": len(train_batch) / (time.time() - start),
                "epoch": epoch,
            }
            start = time.time()
            tracker.log_stats(
                epoch_stats, samples_trained, "samples_trained", extra_stats={"global_step": samples_trained}
            )

            # Eval model every eval_freq samples if configured
            if eval_freq is not None and (samples_trained - last_eval_samples) >= eval_freq:
                # Log previous eval results
                prev_eval_episode_stats = ray.get(eval_future)
                tracker.log_stats(
                    aggregate_numeric_episode_stats(prev_eval_episode_stats),
                    last_eval_samples,
                    "samples_trained",
                    extra_stats={"global_step": last_eval_samples},
                )

                best_metrics = maybe_update_best_metrics(
                    best_metrics, best_to_step, prev_eval_episode_stats, eval_global_step, lora_dir
                )

                # Save and swap to the latest LoRA right before starting eval.
                # This avoids mutating adapter state while an eval is in-flight.
                save_refs = [model.save_lora.remote(lora_dir) for model in policy_group.models]
                lora_paths = ray.get(save_refs)
                lora_path = lora_paths[0]  # All return the same path, use rank 0's result
                llm_backend.update_lora(lora_path)

                # Start new eval
                eval_future = eval_model(rollout_coordinator, samples_trained)
                last_eval_samples = samples_trained
                eval_global_step = ray.get(policy_group.models[0].global_step.remote())

    # Final evaluation
    if samples_trained > last_eval_samples:
        # Log previous eval results
        prev_eval_episode_stats = ray.get(eval_future)
        tracker.log_stats(
            aggregate_numeric_episode_stats(prev_eval_episode_stats),
            last_eval_samples,
            "samples_trained",
            extra_stats={"global_step": last_eval_samples},
        )

        best_metrics = maybe_update_best_metrics(
            best_metrics, best_to_step, prev_eval_episode_stats, eval_global_step, lora_dir
        )

        # Save and swap to the latest LoRA right before starting eval.
        # This avoids mutating adapter state while an eval is in-flight.
        save_refs = [model.save_lora.remote(lora_dir) for model in policy_group.models]
        lora_paths = ray.get(save_refs)
        lora_path = lora_paths[0]  # All return the same path, use rank 0's result
        llm_backend.update_lora(lora_path)

        # Start new eval
        eval_future = eval_model(rollout_coordinator, samples_trained)
        last_eval_samples = samples_trained
        eval_global_step = ray.get(policy_group.models[0].global_step.remote())

        # Wait for the final eval to complete
        final_eval_episode_stats = ray.get(eval_future)
        tracker.log_stats(
            aggregate_numeric_episode_stats(final_eval_episode_stats),
            samples_trained,
            "samples_trained",
            extra_stats={"global_step": samples_trained},
        )

        best_metrics = maybe_update_best_metrics(
            best_metrics, best_to_step, final_eval_episode_stats, eval_global_step, lora_dir
        )

    # Wrap up the W&B run
    finish_wandb(config)


if __name__ == "__main__":
    main()
