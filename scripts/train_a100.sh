#!/usr/bin/env bash
# From a checkout with requirements.txt and CUDA-enabled PyTorch installed.
set -euo pipefail
cd "$(dirname "$0")/.."

python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Select the A100 environment and install CUDA-enabled PyTorch.")
name = torch.cuda.get_device_name(0)
if "A100" not in name:
    raise SystemExit(f"Expected an A100, found {name}. Use the Python entry points to train on other devices.")
print(f"{name}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB, BF16={torch.cuda.is_bf16_supported()}")
PY

run_group="runs/a100-$(date -u +%Y%m%dT%H%M%SZ)-$$"
python -m aim_quant.download
python -m aim_quant.panel --device cuda
python -m aim_quant.train --device cuda --epochs 3 --run "$run_group/fusion"
python -m aim_quant.train --device cuda --epochs 3 --price-only --run "$run_group/prices"
python -m aim_quant.predict --device cuda --run "$run_group/fusion" --ticker QCOM
python -m aim_quant.report --runs "$run_group" --out "$run_group/report.html"
