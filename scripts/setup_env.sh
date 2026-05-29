#!/usr/bin/env bash
set -euo pipefail

uv pip install -U vllm --pre \
    --extra-index-url "https://wheels.vllm.ai/nightly/cu129" \
    --extra-index-url "https://download.pytorch.org/whl/cu129" \
    --index-strategy unsafe-best-match

uv pip install -e ".[dev]"

MINOR="$(python -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
ARCH="$(uname -m)"
NLE_WHEEL="https://github.com/BartekCupial/nle/releases/download/v1.2.1/nle-1.2.0-${MINOR}-${MINOR}-manylinux_2_17_${ARCH}.manylinux2014_${ARCH}.whl"
uv pip install "$NLE_WHEEL"

uv pip install --reinstall-package gymnasium "gymnasium==0.29"

# this one can take around an hour or even more, feel free to comment it out if you just want to run eval
uv pip install flash-attn --no-build-isolation

python - <<'PY'
import codehack
import gymnasium
import nle
import nle_progress
import torch
import vllm

print(f"codehack: {codehack.__file__}")
print(f"gymnasium: {gymnasium.__version__}")
assert gymnasium.__version__ == "0.29.0", "Gymnasium should be pinned to 0.29"
print(f"nle: {nle.__file__}")
print(f"nle_progress: {nle_progress.__file__}")
print(f"torch: {torch.__version__} cuda={torch.version.cuda}")
print(f"vllm: {vllm.__version__}")
PY
