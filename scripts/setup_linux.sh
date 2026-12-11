#!/usr/bin/env bash
# Creates .venv and installs PyTorch with CUDA (falls back to CPU if no NVIDIA GPU).
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU found, installing CUDA PyTorch"
  pip install torch --index-url https://download.pytorch.org/whl/cu124
else
  echo "No NVIDIA GPU found, installing CPU PyTorch"
  pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
pip install -r requirements.txt pyarrow
python -m starseed info
