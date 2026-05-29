import hashlib
import json
import logging
import os
import pickle
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from codehack_baselines.agents.dummy import DummyAgent
from codehack_baselines.agents.random_agent import RandomAgent
from codehack_baselines.envs import make_env
from codehack_baselines.utils.dicts import iterate_recursively

log = logging.getLogger(__name__)

RAY_IMPORT_ERROR = None
try:
    import ray
except ImportError as import_error:
    ray = None
    RAY_IMPORT_ERROR = import_error


def _ray_remote(cls):
    return ray.remote(cls) if ray is not None else cls


def _require_ray():
    if ray is None:
        raise ImportError(
            "Ray is required for RolloutCoordinator. Use RolloutWorker directly for local smoke tests."
        ) from (RAY_IMPORT_ERROR)


def get_unique_seed(base_seed: int, env_seed: int) -> int:
    """
    Generate a unique seed by combining base_seed with env_seed.
    Uses hashing to ensure reproducibility within a job while avoiding overlap across jobs.
    """
    # Create a deterministic hash from the combined identifiers
    seed_str = f"{base_seed}_{env_seed}" if base_seed else str(time.time_ns())
    hash_val = int(hashlib.sha256(seed_str.encode()).hexdigest(), 16)

    # Truncate to valid numpy seed range (0 to 2^32 - 1)
    return hash_val % (2**32)


def save_trajectories(trajectory, stats, suffix="", trajectories_dir="trajectories"):
    """
    Save collected trajectories to disk.

    Args:
        trajectories: List of trajectories to save
        stats: List of stats to save
        suffix: Optional string to append to filename
    """
    # Replace any slashes in the suffix with underscores
    suffix = suffix.replace("/", "_")
    filepath = f"{trajectories_dir}/{suffix}.pkl"

    # Save both trajectories and stats in the same file
    data_to_save = {"trajectory": trajectory, "stats": stats}

    with open(filepath, "wb") as f:
        pickle.dump(data_to_save, f)

    print(f"Saved trajectory and stats to {filepath}")
    return filepath


class EnvRunner:
    def __init__(self, agent_factory, config):
        self.config = config
        self.agent = agent_factory.create_agent()
        self.tokenizer = self.agent.llm_backend.tokenizer or AutoTokenizer.from_pretrained(
            config.vllm.tokenizer or config.vllm.pretrain, use_fast=False
        )
        self.non_eos_penalty = self.config.generation_config.non_eos_penalty
        # its possible to add more
        self.stop_tokens = [self.tokenizer.eos_token_id]

        logging.basicConfig(
            format="%(asctime)s %(levelname)-8s %(message)s",
            level=logging.INFO,
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    def reset(self, env_name, task, csv_filename=None, seed=None):
        self.env = make_env(env_name, task, self.config, csv_filename=csv_filename)
        self.jsonl_filename = str(csv_filename).replace(".csv", ".jsonl") if csv_filename else None

        unique_seed = get_unique_seed(seed, self.config.envs.env_kwargs.seed)
        random.seed(unique_seed)
        self.obs, _ = self.env.reset(seed=unique_seed)

        self.agent.reset()

        self.orig_env_reward = 0.0
        self.episode_return = 0
        self.episode_len = 0

        self.prev_action = None
        self.input_tokens = 0
        self.output_tokens = 0

        self.model_outputs = ""

        self.invalid_action_count = 0
        self.feedback_to_invalid_action = None

        self.agent.prompt_builder.update_instruction_prompt(self.env.get_instruction_prompt())

    def _reward_shaping(self, agent_output_text_token_ids):
        assert self.config.agent.actor.sampling_params.include_stop_str_in_output

        reward = 0

        # Check there is EOS token
        if len(agent_output_text_token_ids) == self.config.agent.actor.sampling_params.max_tokens:
            if self.non_eos_penalty != 0:
                print(
                    f"Applied penalty for lack of EOS token, length: {len(agent_output_text_token_ids)}, max_tokens: {self.config.agent.actor.sampling_params.max_tokens}"
                )
            self.penalty_count += 1
            reward += self.non_eos_penalty

        return reward

    async def step(self):
        # Let the agent produce an action.
        (
            agent_output_text,
            agent_output_text_without_thinking,
            parsed_action,
            agent_output_text_token_ids,
            prompt_token_ids,
            logprob,
            input_prompt,
            total_num_output_tokens,
        ) = await self.agent.act(self.obs, self.prev_action)

        if prompt_token_ids is None:
            log.info(f"agent_output_text_token_ids: {agent_output_text_token_ids}")
            log.info(f"parsed action: {parsed_action}")
            log.info(f"agent output text: {agent_output_text}")
            log.info(f"agent output text without thinking: {agent_output_text_without_thinking}")
            log.info(f"prev action: {self.prev_action}")
            log.info("input_prompt:")
            log.info(input_prompt)

        # Add to jsonl file
        with open(self.jsonl_filename, "a") as f:
            f.write(
                json.dumps(
                    input_prompt
                    + [
                        {
                            "num_prompt_token_ids": len(prompt_token_ids),
                            "num_agent_output_text_token_ids": len(agent_output_text_token_ids),
                            "total_num_output_tokens": total_num_output_tokens,
                            "episode_step": self.episode_len,
                        }
                    ]
                )
            )

        if isinstance(self.agent, (DummyAgent, RandomAgent)):
            parsed_action = random.choice(self.env.actions)
            agent_output_text = parsed_action
            agent_output_text_without_thinking = parsed_action
            agent_output_text_token_ids = self.tokenizer.encode(parsed_action, add_special_tokens=False) or [
                self.tokenizer.eos_token_id
            ]
            total_num_output_tokens = len(agent_output_text_token_ids)

        self.prev_action = parsed_action
        self.input_tokens += len(prompt_token_ids)
        self.output_tokens += total_num_output_tokens

        valid_action = self.env.check_action_validity(parsed_action)

        # Penalize for invalid actions
        if valid_action != parsed_action:
            print(f"Invalid action: {parsed_action}")
            self.invalid_action_count += 1
            self.feedback_to_invalid_action = (
                f"Your previous output did not contain a valid action. Defalted to action: {valid_action}\n\n"
            )
            invalid_action_penalty = self.config.generation_config.invalid_action_penalty
        else:
            invalid_action_penalty = 0
            self.feedback_to_invalid_action = None

        try:
            self.obs, rew, term, trun, info = self.env.step(valid_action)
        except Exception as e:
            log.info(f"Error in env.step: {e}")
            log.info(self.obs["text"]["short_term_context"])
            raise e

        self.orig_env_reward += rew

        # TODO: check if this is used in the CodeHack agent
        if self.feedback_to_invalid_action:
            self.obs["text"]["long_term_context"] = (
                self.feedback_to_invalid_action + self.obs["text"]["long_term_context"]
            )

        tokens = self.tokenizer.convert_ids_to_tokens(agent_output_text_token_ids)
        text = self.tokenizer.convert_tokens_to_string(tokens)

        if self.config.envs.env_kwargs.record_videos:
            self.env.set_text(text)

        self.model_outputs += "\n_____________\n" + text

        rew += invalid_action_penalty

        self.episode_return += rew
        self.episode_len += 1

        if term or trun:
            episode_extra_stats = info.get("episode_extra_stats", {})

            episode_extra_stats["reward"] = self.episode_return
            episode_extra_stats["len"] = self.episode_len
            episode_extra_stats["true_objective"] = info.get("true_objective", self.orig_env_reward)

            episode_extra_stats["input_tokens"] = self.input_tokens
            episode_extra_stats["output_tokens"] = self.output_tokens

            episode_extra_stats["model_outputs"] = self.model_outputs
            episode_extra_stats["invalid_action_frequency"] = self.invalid_action_count / self.episode_len

            episode_extra_stats.update(self.env.get_stats())

            info["episode_extra_stats"] = episode_extra_stats

        return dict(
            obs=self.obs,
            reward=rew,
            terminated=term,
            truncated=trun,
            info=info,
            agent_output_text=agent_output_text,
            agent_output_text_without_thinking=agent_output_text_without_thinking,
            parsed_action=parsed_action,
            valid_action=valid_action,
            agent_output_text_token_ids=agent_output_text_token_ids,
            prompt_token_ids=prompt_token_ids,
            logprob=logprob,
            input_prompt=input_prompt,
        )


class EvalWorker:
    def __init__(self, agent_factory, env_name, task_list, worker_id, config):
        self.config = config
        self.env_name = env_name
        self.worker_id = worker_id
        self.task_list = task_list

        self.output_dir = Path(config.exp_manager.output_dir)

        self.env_runner = EnvRunner(agent_factory, config)

    def reset(self, task, episode_idx, epoch):
        csv_filename = (
            self.output_dir
            / self.env_name
            / task
            / f"eval_{epoch}_worker_{self.worker_id:01d}_{task}_run_{episode_idx:02d}.csv"
        )

        self.env_runner.reset(env_name=self.env_name, task=task, csv_filename=csv_filename, seed=episode_idx)

    async def evaluate_episode(self, task, episode_idx, epoch):
        self.reset(task, episode_idx, epoch)

        while True:
            # step the env
            step_return = await self.env_runner.step()
            term = step_return["terminated"]
            trun = step_return["truncated"]
            info = step_return["info"]

            if term or trun:
                break

        episode_log = info.get("episode_extra_stats", dict())

        return episode_log

    async def save_episode(self, task, episode_idx, epoch):
        self.reset(task, episode_idx, epoch)

        input_prompts = []
        observations = []

        env_actions = []
        agent_output_texts = []
        agent_output_texts_without_thinking = []
        parsed_actions = []
        valid_actions = []

        rewards = []
        terms = []
        truncs = []

        while True:
            step_return = await self.env_runner.step()

            observations.append(deepcopy(step_return["obs"]))
            input_prompts.append(step_return["input_prompt"])

            agent_output_text = step_return["agent_output_text"]
            agent_output_text_without_thinking = step_return["agent_output_text_without_thinking"]
            parsed_action = step_return["parsed_action"]
            valid_action = step_return["valid_action"]
            env_action = self.env_runner.env.language_action_space.map(valid_action)

            agent_output_texts.append(agent_output_text)
            agent_output_texts_without_thinking.append(agent_output_text_without_thinking)
            parsed_actions.append(parsed_action)
            valid_actions.append(valid_action)
            env_actions.append(env_action)

            rewards.append(step_return["reward"])
            terms.append(step_return["terminated"])
            truncs.append(step_return["truncated"])

            term = step_return["terminated"]
            trun = step_return["truncated"]
            info = step_return["info"]

            if term or trun:
                break

        episode_log = info.get("episode_extra_stats", dict())

        # TODO: add the first observation as well?
        # NOTE: current structure is a_t is aligned with o_{t + 1}, except for input prompts which is o_t
        episode_df = pd.DataFrame(
            {
                "agent_output_texts": agent_output_texts,
                "agent_output_texts_without_thinking": agent_output_texts_without_thinking,
                "parsed_actions": parsed_actions,
                "valid_actions": valid_actions,
                "env_actions": env_actions,
                "rewards": rewards,
                "terms": terms,
                "truncs": truncs,
                "tty_chars": [obs["obs"]["tty_chars"].flatten() for obs in observations],
                "tty_colors": [obs["obs"]["tty_colors"].flatten() for obs in observations],
                "tty_cursor": [obs["obs"]["tty_cursor"].flatten() for obs in observations],
                "blstats": [obs["obs"]["blstats"].flatten() for obs in observations],
                "short_term_context": [obs["text"]["short_term_context"] for obs in observations],
                "long_term_context": [obs["text"]["long_term_context"] for obs in observations],
                "input_prompts": input_prompts,
            }
        )

        # Define the output path for the Parquet file
        suffix = f"{task}_epoch_{epoch}_run_{episode_idx:02d}".replace("/", "_")
        filepath = self.output_dir / f"{suffix}.parquet"
        Path(filepath).parent.mkdir(exist_ok=True, parents=True)

        # Save the DataFrame to a Parquet file with Snappy compression
        episode_df.to_parquet(filepath, engine="pyarrow", compression="snappy")

        print(f"Saved trajectory and stats to {filepath}")

        # Save jsonl
        entry = {}
        for _, key, value in iterate_recursively(episode_log):
            # Only include numerical values (including numpy types)
            if isinstance(value, (int, float, np.integer, np.floating)):
                entry[key] = float(value)  # Convert to Python float for JSON serialization

        # Write to JSONL file
        jsonl_filename = os.path.join(self.output_dir, f"{self.config.agent.type}_raw_numerical.jsonl")
        print(f"Saving numerical results to {jsonl_filename}...")
        with open(jsonl_filename, "a") as f:
            f.write(json.dumps(entry) + "\n")

        return episode_log


class RolloutWorker:
    def __init__(self, agent_factory, env_name, task_list, worker_id, config):
        self.config = config
        self.env_name = env_name
        self.worker_id = worker_id
        self.task_list = task_list
        self.output_dir = Path(config.exp_manager.output_dir)

        self.env_runner = EnvRunner(agent_factory, config)

        self.episode_idx = 0
        self.reset()

    def reset(self):
        task = random.choice(self.task_list)
        csv_filename = (
            self.output_dir
            / self.env_name
            / task
            / f"worker_{self.worker_id:01d}_{task}_run_{self.episode_idx:04d}.csv"
        )

        self.env_runner.reset(env_name=self.env_name, task=task, csv_filename=csv_filename)

        self.episode_idx += 1

    async def collect_data(self, steps_to_collect: int, break_on_done: bool = False):
        """
        Collect 'steps_to_collect' steps of experience (or until that many steps have passed).
        Returns a list of (obs, action, reward) tuples and the number of steps actually collected.
        If episodes end, it automatically starts new ones.
        """
        collected = []
        episodic_stats = []
        total_env_steps = 0

        for _ in range(steps_to_collect):
            step_return = await self.env_runner.step()
            total_env_steps += step_return["info"].get("episode_extra_stats", {}).get("env_steps", 1)
            rew = step_return["reward"]
            term = step_return["terminated"]
            trun = step_return["truncated"]
            info = step_return["info"]
            prompt_token_ids = step_return["prompt_token_ids"]
            agent_output_text_token_ids = step_return["agent_output_text_token_ids"]
            logprob = step_return["logprob"]

            # save data
            collected.append((prompt_token_ids, agent_output_text_token_ids, rew, trun, term or trun, logprob))

            if term or trun:
                episodic_stats.append(info.get("episode_extra_stats", dict()))
                self.reset()
                if break_on_done:
                    break

        # append the last obs for last value computation
        collected.append((prompt_token_ids, [0], -100, term, trun, -100))

        return collected, episodic_stats, total_env_steps


@_ray_remote
class RemoteRolloutWorker(RolloutWorker):
    pass


@_ray_remote
class RemoteEvalWorker(EvalWorker):
    pass


@_ray_remote
class RolloutCoordinator:
    def __init__(self, agent_factory, config):
        _require_ray()
        self.agent_factory = agent_factory
        self.config = config

        # Task dictionary for data collection
        self.env_names = self.config.envs.train_env_names.split("-")
        self.task_dict = {env_name: self.config.tasks[f"{env_name}_tasks"] for env_name in self.env_names}

        # Task dictionary for evaluation
        self.eval_envs_names = self.config.envs.eval_env_names.split("-")
        self.eval_task_dict = {env_name: self.config.tasks[f"{env_name}_tasks"] for env_name in self.eval_envs_names}

        self.steps_per_rollout = config.exp_manager.steps_per_rollout  # Steps requested each call to collect_data

    def _maybe_init_eval_workers(self) -> None:
        if hasattr(self, "eval_workers"):
            return

        self.eval_workers = []
        for env_name in self.env_names:
            for worker_id in range(self.config.exp_manager.num_eval_workers):
                w = RemoteEvalWorker.remote(
                    self.agent_factory, env_name, self.task_dict[env_name], worker_id, self.config
                )
                self.eval_workers.append(w)

    def _maybe_init_rollout_workers(self) -> None:
        if hasattr(self, "workers"):
            return

        # Suppose we want one RolloutWorker per env_name * worker_count
        self.workers = []
        for env_name in self.env_names:
            for worker_id in range(self.config.exp_manager.num_rollout_workers):
                w = RemoteRolloutWorker.remote(
                    self.agent_factory, env_name, self.task_dict[env_name], worker_id, self.config
                )
                self.workers.append(w)

    def collect(self, n_rollouts=128, break_on_done=False):
        """
        Collect n_samples steps of data from all workers combined.
        Returns: a list of trajectories (obs, action, reward), aggregated from all workers.

        We'll use a loop that requests chunks of data from each worker until we have n_samples total.
        """
        self._maybe_init_rollout_workers()

        all_data = []
        all_stats = []
        total_collected_env_steps = 0
        total_collected = 0
        expected_collected = 0
        active_futures = {}  # worker -> future mapping

        # Initial dispatch
        for i, worker in enumerate(self.workers):
            future = worker.collect_data.remote(self.steps_per_rollout, break_on_done)
            active_futures[worker] = future
            expected_collected += 1

        while total_collected < n_rollouts:
            # Wait for any task to complete
            futures = list(active_futures.values())
            finished, remaining = ray.wait(futures, num_returns=1, timeout=None)
            finished_future = finished[0]

            # Find which worker completed
            worker = [w for w, f in active_futures.items() if f == finished_future][0]

            # Process results
            collected_batch, episodic_stats, collected_env_steps = ray.get(finished_future)
            all_data.append(collected_batch)
            all_stats.extend(episodic_stats)
            total_collected_env_steps += collected_env_steps

            # If we are collecting with rejection sampling check if the trajectory is successful
            if self.config.collection.rejection_sampling and not self._check_trajectory_success(
                collected_batch, self.config.collection.reward_threshold
            ):
                expected_collected -= 1
            else:
                # No rejection sampling or trajectory is successful
                total_collected += 1
                expected_collected -= 1

            # Immediately dispatch new task if needed
            if total_collected + expected_collected < n_rollouts:
                new_future = worker.collect_data.remote(self.steps_per_rollout, break_on_done)
                active_futures[worker] = new_future
                expected_collected += 1
            else:
                active_futures.pop(worker)

        return all_data[:n_rollouts], all_stats, total_collected_env_steps

    def run_evaluation(self, epoch, save_episodes=False):
        """
        Evaluate all requested env_name/task/episode combinations using the
        same workers in asynchronous fashion. Reuses the same workers from
        self.workers, letting each worker handle its own reset internally.
        """
        self._maybe_init_eval_workers()

        # Build a list of all evaluation tasks to run
        eval_tasks = []
        for env_name in self.eval_envs_names:
            tasks = self.eval_task_dict[env_name]
            num_episodes = self.config.eval.num_episodes[env_name]
            for task in tasks:
                for episode_idx in range(num_episodes):
                    eval_tasks.append((env_name, task, episode_idx))

        # We'll track the total number of tasks for a progress bar
        from collections import deque

        from tqdm import tqdm

        tasks_queue = deque(eval_tasks)
        total_tasks = len(eval_tasks)

        pbar = tqdm(total=total_tasks, desc="Evaluating")

        active_eval = {}
        results = []
        # Assign an initial task to each worker (if any remain in tasks_queue)
        for worker in self.eval_workers:
            if tasks_queue:
                env_name, task, episode_idx = tasks_queue.popleft()
                if save_episodes:
                    fut_eval = worker.save_episode.remote(task, episode_idx, epoch)
                else:
                    fut_eval = worker.evaluate_episode.remote(task, episode_idx, epoch)
                active_eval[worker] = (fut_eval, env_name, task, episode_idx)

        # As soon as a worker finishes an eval, assign it another task if any remain
        while active_eval:
            # We wait for one of the active evaluation tasks to finish
            done, pending = ray.wait([f[0] for f in active_eval.values()], num_returns=1, timeout=None)
            done_future = done[0]

            # Find which worker just finished
            finished_worker = None
            for w, (f, env_name, task, idx) in active_eval.items():
                if f == done_future:
                    finished_worker = w
                    break

            # Fetch the result
            episode_log = ray.get(done_future)
            results.append(episode_log)
            pbar.update(1)

            # Remove this worker's future from active_eval
            del active_eval[finished_worker]

            # Assign the next task from the queue if any remain
            if tasks_queue:
                env_name, task, episode_idx = tasks_queue.popleft()
                if save_episodes:
                    new_future = finished_worker.save_episode.remote(task, episode_idx, epoch)
                else:
                    new_future = finished_worker.evaluate_episode.remote(task, episode_idx, epoch)
                active_eval[finished_worker] = (new_future, env_name, task, episode_idx)
            # If no tasks left, that worker is simply idle until we exit

        pbar.close()
        return results

    def shutdown(self):
        for w in self.workers:
            ray.kill(w)
        ray.shutdown()

    def _check_trajectory_success(self, trajectory, threshold=0.8):
        """
        Check if a trajectory is successful based on rewards and completion.

        Args:
            trajectory: List of (obs, action, reward, truncated, done, logprob) tuples
            threshold: threshold reward for a trajectory to be considered successful

        Returns:
            bool: Whether the trajectory is considered successful
        """
        if not trajectory:
            return False

        # Get total reward excluding final step (which is padding)
        total_reward = sum(reward for _, _, reward, _, _, _ in trajectory[:-1])
        reward_success = total_reward >= threshold

        return reward_success
