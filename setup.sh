#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -c 'import torch,transformers; print(torch.__version__, transformers.__version__,torch.version.cuda,torch.cuda.device_count()); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
mkdir -p runs
python -m pip freeze > runs/installed.txt
