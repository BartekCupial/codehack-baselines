import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)


def save_slurm_job_info(output_dir: str | Path) -> None:
    """Persist SLURM metadata for this run, if available."""
    slurm_fields = {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    slurm_fields = {k: v for k, v in slurm_fields.items() if v is not None}
    if not slurm_fields:
        return

    output_path = Path(output_dir) / "slurm_job_info.json"
    with output_path.open("w") as f:
        json.dump(slurm_fields, f, indent=2)
    log.info(f"Saved SLURM metadata to {output_path}")
