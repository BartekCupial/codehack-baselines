import json
import logging
import os
from datetime import datetime

import hydra
import numpy as np
import omegaconf
import ray
from omegaconf import DictConfig, OmegaConf
from tensorboardX import SummaryWriter

from codehack_baselines.agents import AgentFactory
from codehack_baselines.inference.backend import LLMBackend
from codehack_baselines.rollout_orchestrator import RolloutCoordinator
from codehack_baselines.utils.ray import setup_ray
from codehack_baselines.utils.stats_tracker import StatsTracker, aggregate_numeric_episode_stats
from codehack_baselines.utils.wandb_utils import init_wandb

log = logging.getLogger(__name__)


def resolve_lora_parent_dir(lora_path: str) -> str:
    lora_path = os.path.abspath(lora_path)
    if os.path.basename(lora_path) == "policy_adapter":
        return os.path.dirname(lora_path)
    return lora_path


@hydra.main(config_path="codehack_baselines/configs", config_name="config", version_base="1.4")
def main(config: DictConfig):
    resolved_config = omegaconf.OmegaConf.to_container(config, resolve=True)
    print(json.dumps(resolved_config, indent=2, ensure_ascii=False))

    time_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    init_wandb(config, time_stamp)
    setup_ray()

    init_lora_path = config.lora.get("init_path", None)
    if init_lora_path:
        lora_parent_dir = resolve_lora_parent_dir(init_lora_path)
        # Keep evaluation artifacts colocated with the checkpoint used for inference.
        config.exp_manager.output_dir = os.path.join(lora_parent_dir, f"eval_zero_shot_{time_stamp}")
    else:
        config.exp_manager.output_dir = os.path.join(
            config.exp_manager.output_dir, config.common.experiment, time_stamp
        )

    config.envs.codehack_kwargs.savedir = config.exp_manager.output_dir

    # Save omega config to output directory
    os.makedirs(config.exp_manager.output_dir, exist_ok=True)
    with open(os.path.join(config.exp_manager.output_dir, "config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(config, resolve=True))

    llm_backend = LLMBackend(config)
    if init_lora_path:
        if config.inference.use_vllm and config.lora.enabled:
            llm_backend.update_lora(os.path.abspath(init_lora_path))
            log.info(f"Initialized vLLM with LoRA adapter for collection: {init_lora_path}")
        else:
            log.warning(
                "Ignoring lora.init_path because vLLM or LoRA is disabled "
                f"(use_vllm={config.inference.use_vllm}, lora.enabled={config.lora.enabled})."
            )
    agent_factory = AgentFactory(llm_backend, config)
    rollout_coordinator = RolloutCoordinator.remote(agent_factory, config)

    summary_dir = os.path.join(config.exp_manager.output_dir, "summary")
    writer = SummaryWriter(summary_dir, flush_secs=config.exp_manager.flush_summaries_interval)
    tracker = StatsTracker(config, writer)

    log.info("Running evaluation...")
    results = ray.get(rollout_coordinator.run_evaluation.remote(0, save_episodes=True))
    log.info("Evaluation complete.")

    aggregated_stats = aggregate_numeric_episode_stats(results)

    if config.common.with_wandb:
        tracker.log_stats(aggregated_stats, 0, "step")

    print("Averaged Stats:")
    print(json.dumps({key: np.mean(value) for key, value in aggregated_stats.items()}, indent=4))

    # Save averaged results to JSON
    averaged_stats_filename = f"{config.exp_manager.output_dir}/{config.agent.type}_averaged_stats.json"
    print(f"Saving averaged stats to {averaged_stats_filename}...")
    with open(averaged_stats_filename, "w") as f:
        json.dump({key: np.mean(value) for key, value in aggregated_stats.items()}, f, indent=4)

    ray.shutdown()


if __name__ == "__main__":
    main()
