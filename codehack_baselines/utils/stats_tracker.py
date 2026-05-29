import logging
from collections import deque
from typing import Dict, List

import numpy as np

import wandb
from codehack_baselines.utils.dicts import iterate_recursively

log = logging.getLogger(__name__)


def aggregate_numeric_episode_stats(episode_stats: List[Dict]) -> Dict[str, float]:
    """Given a list of episode statistics (dictionaries), collect all numeric values under each key and group them into lists.

    Args:
        episode_stats (List[Dict]): List of episode statistics dictionaries, typically returned from multiple evaluation episodes.

    Returns:
        Dict[str, List[float]]: Mapping from metric keys to lists of numeric values aggregated across all episodes.
    """
    aggregated = {}
    for stat in episode_stats:
        for _, key, value in iterate_recursively(stat):
            aggregated.setdefault(key, []).append(value)

    summary_stats = {}
    for key, values in aggregated.items():
        numeric_values = [float(v) for v in values if isinstance(v, (int, float, np.integer, np.floating))]
        if numeric_values:
            summary_stats[key] = numeric_values

    return summary_stats


class StatsTracker:
    """Tracks and reports environment statistics during training runs.

    Aggregates episode statistics, maintains rolling averages, and logs metrics
    to both TensorBoard and Weights & Biases (when enabled). Handles nested
    metric structures and different data types appropriately.

    Attributes:
        config: Configuration object with:
            - exp_manager.stats_avg: Window size for rolling averages
            - common.with_wandb: Flag for Weights & Biases integration
        writer: SummaryWriter for TensorBoard logging
        episodes_collected (int): Total number of episodes processed
        policy_avg_stats (dict): Dictionary mapping metric names to deques
            maintaining rolling averages using configured window size
    """

    def __init__(self, config, writer):
        self.config = config
        self.writer = writer
        self.episodes_collected = 0
        self.policy_avg_stats = {}

    def log_stats(self, stats: Dict, step_count: int, step_name: str, extra_stats: Dict | None = None):
        """Log statistics to TensorBoard and optionally WandB.

        Handles different data types appropriately:
        - Numeric arrays: Log histograms for multi-dimensional data,
          scalar means for all dimensions
        - Strings: Log text samples with last entry displayed
        - Special handling for environment step counter

        Args:
            stats (dict): Dictionary of metrics to log. Values can be:
                - Numeric scalars/arrays
                - String arrays
            step_count (int): Current training step counter for x-axis
        """
        wandb_payload = {step_name: step_count}

        for key, value in stats.items():
            value = np.array(value)
            if np.issubdtype(value.dtype, np.number):
                if value.ndim > 1:
                    # For multi-dimensional numeric arrays, log as histogram
                    mean_value = np.mean(value)
                    self.writer.add_histogram(key, np.mean(value, axis=0), step_count)
                    # Also log the mean as a scalar for convenience
                    self.writer.add_scalar(f"{key}_mean", mean_value, step_count)
                    wandb_payload[f"{key}_mean"] = mean_value
                else:
                    # For 1D numeric arrays, log the mean as a scalar
                    mean_value = np.mean(value)
                    median_value = np.median(value)
                    min_value = np.min(value)
                    max_value = np.max(value)
                    log.info(f"{key}: {mean_value}")
                    self.writer.add_scalar(key, mean_value, step_count)
                    self.writer.add_scalar(f"{key}/mean", mean_value, step_count)
                    self.writer.add_scalar(f"{key}/median", median_value, step_count)
                    self.writer.add_scalar(f"{key}/min", min_value, step_count)
                    self.writer.add_scalar(f"{key}/max", max_value, step_count)
                    wandb_payload[key] = mean_value
                    wandb_payload[f"{key}/mean"] = mean_value
                    wandb_payload[f"{key}/median"] = median_value
                    wandb_payload[f"{key}/min"] = min_value
                    wandb_payload[f"{key}/max"] = max_value
            elif np.issubdtype(value.dtype, np.dtype("U")) or np.issubdtype(value.dtype, np.dtype("S")):
                string = str(value[-1].item())
                self.writer.add_text(key, string, step_count)

                # if self.config.common.with_wandb:
                #     formatted_string = string.replace("\n", "<br>")
                # wandb.log({key: wandb.Html(f"<p>{formatted_string}</p>")}, step=step_count)

        if extra_stats:
            for key, value in extra_stats.items():
                self.writer.add_scalar(key, value, step_count)
                wandb_payload[key] = value

        self.writer.add_scalar(step_name, step_count, step_count)
        if self.config.common.with_wandb:
            wandb.log(wandb_payload)

    def log_episode_stats(self, stats: List[Dict], step_count: int, step_name: str, extra_stats: Dict | None = None):
        """Process and store statistics from completed episode(s).

        Maintains rolling averages using configured window size. Handles nested
        metric structures through recursive iteration. Automatically logs
        aggregated statistics after processing.

        Args:
            stats (iterable): Nested structure of episode statistics.
                Typical structure:
                [{
                    'progression': 1,
                    'reward': 0.8,
                    'action_frequency': [2, 5],
                }]
            step_count (int): Current training step counter for x-axis
        """
        for s in stats:
            self.episodes_collected += 1
            for _, key, value in iterate_recursively(s):
                if key not in self.policy_avg_stats:
                    self.policy_avg_stats[key] = deque(maxlen=self.config.exp_manager.stats_avg)

                self.policy_avg_stats[key].append(value)

        self.log_stats(self.policy_avg_stats, step_count, step_name, extra_stats=extra_stats)

    @staticmethod
    def _to_jsonable(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        return value

    def state_dict(self) -> Dict:
        return {
            "episodes_collected": int(self.episodes_collected),
            "policy_avg_stats": {
                key: [self._to_jsonable(v) for v in values] for key, values in self.policy_avg_stats.items()
            },
        }

    def load_state_dict(self, state: Dict) -> None:
        if state is None:
            return

        self.episodes_collected = int(state.get("episodes_collected", 0))
        loaded_policy_avg_stats = state.get("policy_avg_stats", {})
        self.policy_avg_stats = {}
        maxlen = self.config.exp_manager.stats_avg
        for key, values in loaded_policy_avg_stats.items():
            self.policy_avg_stats[key] = deque(values, maxlen=maxlen)

        log.info(f"episodes_collected: {self.episodes_collected}")
        log.info(f"policy_avg_stats keys: {list(self.policy_avg_stats.keys())}")
        log.info(f"policy_avg_stats values lengths: {[len(v) for v in self.policy_avg_stats.values()]}")
