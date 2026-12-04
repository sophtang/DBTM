#!/bin/bash
# rebuttal E3 then E4 on one gpu. usage: bash scripts/run_e3_e4.sh <gpu>
GPU="${1:?gpu}"
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/flm:$PWD:${PYTHONPATH:-}" TOKENIZERS_PARALLELISM=false
PY=${PYTHON:-python}
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/e3_e4_diagnostics.py --mode e3 --out scratchpad/e3/e3.json
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/e3_e4_diagnostics.py --mode e4 --out scratchpad/e4/e4.json \
    --steps 25000 50000 75000 100000 150000 200000 300000 400000 500000 600000 700000 800000 900000 975000
