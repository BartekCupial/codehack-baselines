#!/usr/bin/env python3
"""Aggregate completed zero-shot CodeHack evaluation shards.

Only timestamped shards containing ``codehack_averaged_stats.json`` are
considered complete. If a seed has more than one completed attempt, the newest
attempt is selected so retries are never double-counted.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import yaml


EXPERIMENT_PATTERN = re.compile(
    r"^zero_shot_(?P<model>.+?)_codehack_score_"
    r"(?P<action_space>skills|primitives|mixed)_thinking_(?P<thinking>True|False)_"
)


def completed_attempts(results_dir: Path):
    # Only shards that wrote averaged-stats are complete. Thinking True/False for
    # the same model/variant reuse seeds, so thinking is part of the key.
    selected: dict[tuple[str, str, str, int], Path] = {}

    for stats_path in results_dir.glob("zero_shot_*/*/codehack_averaged_stats.json"):
        run_dir = stats_path.parent
        match = EXPERIMENT_PATTERN.match(run_dir.parent.name)
        if match is None:
            continue

        config_path = run_dir / "config.yaml"
        raw_path = run_dir / "codehack_raw_numerical.jsonl"
        if not config_path.is_file() or not raw_path.is_file():
            continue

        with config_path.open() as config_file:
            config = yaml.safe_load(config_file)
        seed = int(config["envs"]["env_kwargs"]["seed"])
        key = (match.group("model"), match.group("action_space"), match.group("thinking"), seed)

        previous = selected.get(key)
        if previous is None or run_dir.name > previous.name:
            selected[key] = run_dir

    return selected


def read_records(raw_path: Path):
    with raw_path.open() as raw_file:
        for line_number, line in enumerate(raw_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {raw_path}:{line_number}") from exc
            yield record


def build_rows(results_dir: Path):
    groups = defaultdict(lambda: {"runs": 0, "rewards": []})

    for (model, action_space, thinking, _seed), run_dir in completed_attempts(results_dir).items():
        group = groups[(model, action_space, thinking)]
        group["runs"] += 1
        for record in read_records(run_dir / "codehack_raw_numerical.jsonl"):
            reward = record.get("reward")
            if isinstance(reward, (int, float)):
                group["rewards"].append(float(reward))

    rows = []
    for (model, action_space, thinking), group in sorted(groups.items()):
        rewards = group["rewards"]
        rows.append(
            {
                "model_slug": model,
                "action_space": action_space,
                "thinking": thinking,
                "runs": group["runs"],
                "finished_episodes": len(rewards),
                "mean_reward": f"{sum(rewards) / len(rewards):.4f}" if rewards else "",
            }
        )
    return rows


def write_csv(rows, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model_slug", "action_space", "thinking", "runs", "finished_episodes", "mean_reward"]
    with tempfile.NamedTemporaryFile(
        mode="w", newline="", dir=output_path.parent, prefix=f".{output_path.name}.", delete=False
    ) as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        temporary_path = Path(output_file.name)
    os.replace(temporary_path, output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/evaluation_summary_by_model_action.csv"),
    )
    args = parser.parse_args()

    rows = build_rows(args.results_dir)
    write_csv(rows, args.output)
    print(f"Wrote {len(rows)} model/action/thinking rows to {args.output}")
    print(f"Completed runs: {sum(row['runs'] for row in rows)}")
    print(f"Finished episodes: {sum(row['finished_episodes'] for row in rows)}")


if __name__ == "__main__":
    main()
