#!/usr/bin/env python3
"""Print raw policy outputs from evaluation rollout parquets.

``agent_output_texts`` holds what the model actually generated and
``agent_output_texts_without_thinking`` holds the same text after thinking is
stripped, so a step where the two differ is a step where the model reasoned
before answering.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


COLUMNS = [
    "agent_output_texts",
    "agent_output_texts_without_thinking",
    "parsed_actions",
    "valid_actions",
    "rewards",
]


def squeeze(text: str) -> str:
    return re.sub(r"\s+", "", text)


def parquet_files(path: Path, limit: int):
    files = [path] if path.is_file() else sorted(path.glob("**/*.parquet"))
    if not files:
        raise SystemExit(f"No rollout parquets found under {path}")
    return files[:limit]


def load(path: Path, limit: int) -> pd.DataFrame:
    frames = []
    for file in parquet_files(path, limit):
        frame = pd.read_parquet(file, columns=COLUMNS)
        frame.insert(0, "run", file.parent.name + "/" + file.stem)
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    for column in ("agent_output_texts", "agent_output_texts_without_thinking"):
        frame[column] = frame[column].astype(str)
    # Stripping also reflows the action tags, so compare without whitespace to
    # avoid counting pure reformatting as reasoning.
    frame["thought"] = frame["agent_output_texts"].map(squeeze) != frame[
        "agent_output_texts_without_thinking"
    ].map(squeeze)
    return frame


def summarize(frame: pd.DataFrame) -> None:
    lengths = frame["agent_output_texts"].str.len()
    thought = frame["thought"]
    print(f"steps                     {len(frame)}")
    print(f"steps with thinking       {thought.sum()} ({100 * thought.mean():.1f}%)")
    print(f"output chars mean/max     {lengths.mean():.0f} / {lengths.max()}")
    if thought.any():
        print(f"  when thinking, mean     {lengths[thought].mean():.0f}")
    print(f"  when not, mean          {lengths[~thought].mean():.0f}")


def show(frame: pd.DataFrame, num: int, chars: int) -> None:
    for _, row in frame.head(num).iterrows():
        print("\n" + "=" * 78)
        print(f"{row['run']}  thinking={row['thought']}  reward={row['rewards']}")
        print(f"parsed_action={row['parsed_actions']!r}  valid={row['valid_actions']}")
        print("-" * 78)
        print(row["agent_output_texts"][:chars])
        if row["thought"]:
            print("--- after stripping thinking ---")
            print(row["agent_output_texts_without_thinking"][:chars])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Run dir, experiment dir, or .parquet file")
    parser.add_argument("--num", type=int, default=3, help="Sample steps to print")
    parser.add_argument("--chars", type=int, default=2000, help="Truncate each output")
    parser.add_argument("--max-files", type=int, default=8, help="Parquets to read")
    parser.add_argument("--thinking-only", action="store_true", help="Only steps that reasoned")
    parser.add_argument("--longest", action="store_true", help="Sample longest outputs first")
    args = parser.parse_args()

    frame = load(args.path, args.max_files)
    summarize(frame)

    if args.thinking_only:
        frame = frame[frame["thought"]]
    if args.longest:
        frame = frame.iloc[frame["agent_output_texts"].str.len().argsort()[::-1]]
    show(frame, args.num, args.chars)


if __name__ == "__main__":
    main()
