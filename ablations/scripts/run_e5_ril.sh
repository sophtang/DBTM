#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
checkpoint=$(realpath -- "${RIL_START_CHECKPOINT:?Set RIL_START_CHECKPOINT to the original 100K commit run checkpoint}")
[[ -f "$checkpoint" ]] || { printf 'Missing checkpoint: %s\n' "$checkpoint" >&2; exit 1; }
arm=${1:-}
case "$arm" in
    temperature) export SOFT_TEMP=1.0 RUN_TAG=e5temp1.0 ;;
    independent) export OT_COUPLING=false RUN_TAG=e5indep ;;
    k2) export TEACHER_ROUNDS=2 DEPTHS="0 1" RUN_TAG=e5k2 ;;
    *) printf 'Usage: %s {temperature|independent|k2} [Hydra overrides...]\n' "$0" >&2; exit 2 ;;
esac
shift
export ARMS=commit MAX_STEPS=150000 RESUME_COMMIT="$checkpoint"
export GPUS_COMMIT=${CUDA_VISIBLE_DEVICES:-0,1}
exec bash "$root/scripts/sweep_iterdistill_lm1b.sh" \
    lr_scheduler.warmup_t=100000 lr_scheduler.t_initial=900000 "$@"
