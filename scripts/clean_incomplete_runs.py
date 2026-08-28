#!/usr/bin/env python3
"""Delete evaluation shards that never finished.

A shard is complete once it holds ``codehack_averaged_stats.json``; anything
else is a job that died part-way and is ignored by the aggregation and
resubmission logic. A *running* job is indistinguishable from a dead one, so
this refuses to touch anything while the queue still has jobs.
"""

from __future__ import annotations

import argparse
import getpass
import re
import shutil
import subprocess
from pathlib import Path

RUN_DIR_PATTERN = re.compile(r"^\d{8}_\d{6}_\d{6}$")
DONE_MARKER = "codehack_averaged_stats.json"


def queued_jobs() -> int | None:
    try:
        result = subprocess.run(
            ["squeue", "-u", getpass.getuser(), "-h"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return len([line for line in result.stdout.splitlines() if line.strip()])


def directory_size(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def incomplete_runs(results_dir: Path):
    for experiment in sorted(results_dir.glob("zero_shot_*")):
        for run_dir in sorted(path for path in experiment.iterdir() if path.is_dir()):
            if not RUN_DIR_PATTERN.match(run_dir.name):
                continue
            if (run_dir / DONE_MARKER).is_file():
                continue
            payload = [path for path in run_dir.rglob("*") if path.name != "config.yaml"]
            yield run_dir, directory_size(run_dir), bool(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--delete", action="store_true", help="Actually delete (default: dry run)")
    parser.add_argument(
        "--config-only",
        action="store_true",
        help="Only shards holding nothing but config.yaml",
    )
    parser.add_argument("--force", action="store_true", help="Skip the queue-is-empty check")
    args = parser.parse_args()

    if args.delete and not args.force:
        pending = queued_jobs()
        if pending is None:
            raise SystemExit("Cannot query squeue; re-run on a login node or pass --force.")
        if pending:
            raise SystemExit(f"{pending} job(s) still queued or running. Wait, or pass --force.")

    runs = list(incomplete_runs(args.results_dir))
    if args.config_only:
        runs = [run for run in runs if not run[2]]

    total = 0
    for run_dir, size, has_payload in runs:
        total += size
        kind = "partial" if has_payload else "config-only"
        print(f"{'deleting' if args.delete else 'would delete'}  {size / 2**20:8.1f} MiB  {kind:11s}  {run_dir}")
        if args.delete:
            shutil.rmtree(run_dir)

    verb = "Deleted" if args.delete else "Would delete"
    print(f"\n{verb} {len(runs)} incomplete shard(s), {total / 2**30:.2f} GiB")
    if not args.delete:
        print("Re-run with --delete to remove them.")


if __name__ == "__main__":
    main()
