# CodeHack Baselines

Training, data-collection, and evaluation baselines for
[BartekCupial/codehack](https://github.com/BartekCupial/codehack), the code
library for
[Up and Down the Abstraction Ladder](https://bartekcupial.github.io/abstraction-ladder/).
This repository is separate because of the packaging purposes.

## Install

```bash
git clone git@github.com:BartekCupial/codehack-baselines.git
cd codehack-baselines

uv venv
source .venv/bin/activate

bash scripts/setup_env.sh
pre-commit install
```

## Run

The CodeHack baselines support three action-space variants:

| Variant | Actions exposed |
| --- | --- |
| `skills` | CodeHack strategy actions only |
| `primitives` | NetHack primitive actions only |
| `mixed` | CodeHack strategy actions plus NetHack primitive actions |

All scripts default to `skills`. Pass `skills`, `primitives`, or `mixed` as the
first argument; any remaining arguments are forwarded to Hydra as overrides.

### Play Manually

```bash
bash scripts/run_play.sh skills
bash scripts/run_play.sh primitives
bash scripts/run_play.sh mixed
```

### Zero-Shot Evaluation

```bash
bash scripts/run_eval.sh skills
bash scripts/run_eval.sh primitives
bash scripts/run_eval.sh mixed
```

### Supervised Fine-Tuning

```bash
bash scripts/run_sft.sh skills
SFT_TRAIN_DATA=/path/to/parquet_or_hf_dataset bash scripts/run_sft.sh primitives
SFT_TRAIN_DATA=/path/to/parquet_or_hf_dataset bash scripts/run_sft.sh mixed
```

If `SFT_TRAIN_DATA` is not set, `run_sft.sh` looks for the matching dataset in
`/scratch/gpfs/KARTHIKN/bc6374/vllm-ppo/results/zero_shot_gemma4_31b_ncw_score_${variant}_thinking_True_use_char_xml_tags_False_max_ep_5000`.

### Reinforcement Learning

```bash
bash scripts/run_rl.sh skills
bash scripts/run_rl.sh primitives
bash scripts/run_rl.sh mixed
```

### GPU Requirements

With the defaults in the scripts:

| Script | GPUs |
| --- | ---: |
| `scripts/run_play.sh` | 0 |
| `scripts/run_eval.sh` | 1 |
| `scripts/run_sft.sh` | 8 |
| `scripts/run_rl.sh` | 8 |

The training scripts use 2 GPUs for vLLM tensor parallelism and 6 trainer GPUs.
Override `vllm.tensor_parallel_size` and `ray.trainer_num_gpus_per_node` to
change this layout.
