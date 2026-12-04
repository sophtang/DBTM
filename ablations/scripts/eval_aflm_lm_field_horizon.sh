#!/bin/bash
# horizon sweep for the LEARNED autonomous field (aflm_lm, parameterization=
# velocity): integrate dX/ds = net(X) over algo.field_horizon at a fixed 64
# euler steps and read gen-ppl / sample-entropy.
#
# identical eval protocol to eval_atm_lm_autonomous_field.sh (mode=sample_eval,
# seed 0, len 128, 1024 seqs = eval_batch 128 x 8, gpt2-large, 64 steps), so the
# rows drop straight into tab:autonomous-field-horizon next to the map-induced
# field, and against the one-step baseline printed at the end.
#
# arms:
#   NEW     ckpt dir from $CKPT_DIR (a run_aflm_lm_field.sh run)
#   V0709   the 07-09 velocity arm of sweep_btm_lm_flow_param.sh (bs256, iid
#           per-token alpha off), stopped at ~100k of 1M
#
# usage:
#   GPU=2 ARM=V0709 bash scripts/eval_aflm_lm_field_horizon.sh
#   GPU=2 ARM=NEW CKPT_DIR=checkpoints/btm_lm/<run> STEP=best_gen_ppl \
#     bash scripts/eval_aflm_lm_field_horizon.sh
#   GPU=2 ARM=V0709 HORIZONS="1 2 4 8 16" bash scripts/eval_aflm_lm_field_horizon.sh
#   GPU=2 ARM=V0709 DT=0.25 HORIZONS="16 32 64 128" \
#     bash scripts/eval_aflm_lm_field_horizon.sh   # fixed step size, steps=H/DT
set -e

SCRIPT_LOC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CHECKPOINT_ROOT=${DBTM_ABLATION_CHECKPOINTS:-$SCRIPT_LOC/../checkpoints/ablations}
CHECKPOINT_ROOT=$(realpath -m -- "$CHECKPOINT_ROOT")
PY=${PYTHON:-python}

GPU="${GPU:-2}"
ARM="${ARM:-V0709}"
STEP="${STEP:-last}"
STEPS="${STEPS:-64}"
# dt = horizon/steps. with STEPS fixed, a large horizon also means a large dt,
# so horizon and integration error are confounded past dt ~ the relaxation time
# constant. set DT to hold the step size fixed instead (steps = ceil(H/DT)).
DT="${DT:-}"
HORIZONS="${HORIZONS:-1 2 4 8 16}"
SCHED_EXP="${SCHED_EXP:-1.0}"
OUT_DIR="${OUT_DIR:-$SCRIPT_LOC/scratchpad/aflm_lm_field_horizon}"

# noise_scale must match what the arm was trained at: the sampler draws the
# initial state from noise_scale * randn.
case "$ARM" in
  V0709) d="$CHECKPOINT_ROOT/btm_lm/aflm_lm_lm1b-wrap_V_velocity_steps64_bs256_2026-07-09_22-35-35"
         NOISE="${NOISE:-1.0}" ;;
  NEW)   d="${CKPT_DIR:?set CKPT_DIR for ARM=NEW}"
         NOISE="${NOISE:-1.2}" ;;
  *)     d="${CKPT_DIR:?unknown ARM; set CKPT_DIR}"
         NOISE="${NOISE:-1.0}" ;;
esac
case "$STEP" in
  last|best_gen_ppl|best_loss) ck="$d/${STEP}.ckpt" ;;
  *)                           ck=$(ls $d/*-${STEP}.ckpt 2>/dev/null | head -1) ;;
esac
[ -e "$ck" ] || { echo "!! $ARM: no ckpt at $d for step $STEP"; exit 1; }

cd $SCRIPT_LOC
mkdir -p $OUT_DIR
export PYTHONPATH="${SCRIPT_LOC}/flm:${SCRIPT_LOC}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TAG="${DT:+dt${DT}}"; TAG="${TAG:-steps${STEPS}}"
TSV="$OUT_DIR/${ARM}_s${STEP}_${TAG}.tsv"
echo -e "arm\tstep\thorizon\tsteps\tdt\tgen_ppl\tentropy" > "$TSV"
echo "ckpt: $ck"

for H in $HORIZONS; do
  if [ -n "$DT" ]; then
    S=$(python -c "import math,sys; print(max(1, math.ceil(float(sys.argv[1])/float(sys.argv[2]))))" "$H" "$DT")
  else
    S=$STEPS
  fi
  dt=$(python -c "import sys; print(float(sys.argv[1])/int(sys.argv[2]))" "$H" "$S")
  log="$OUT_DIR/${ARM}_s${STEP}_h${H}_steps${S}.log"
  CUDA_VISIBLE_DEVICES=$GPU $PY -m btm_lm.train \
    mode=sample_eval algo=aflm_lm data=lm1b-wrap model=small \
    model.length=128 seed=0 \
    algo.parameterization=velocity \
    algo.autonomous=true \
    algo.field_horizon=$H \
    algo.noise_scale=$NOISE \
    algo.schedule_exponent=$SCHED_EXP \
    eval.checkpoint_path=$ck \
    eval.gen_ppl_eval_model_name_or_path=gpt2-large \
    loader.eval_batch_size=128 \
    sampling.num_sample_batches=8 \
    sampling.steps=[$S] \
    eval.generated_samples_path=$OUT_DIR/${ARM}_s${STEP}_h${H}_steps${S}.json \
    wandb=null > "$log" 2>&1 || { echo "$ARM h$H FAILED (see $log)"; continue; }
  ppl=$(grep -oE "Generative perplexity: [0-9.]+" "$log" | tail -1 | grep -oE "[0-9.]+")
  ent=$(grep -oE "Sample entropy: [0-9.]+" "$log" | tail -1 | grep -oE "[0-9.]+")
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$ARM" "$STEP" "$H" "$S" "$dt" "$ppl" "$ent" | tee -a "$TSV"
done

cat <<'REF'

=== reference (already measured, no compute here) ===
map-induced field, same protocol, atm_lm last.ckpt (tab:autonomous-field-horizon):
  H=1   C1 3594.8 (4.830)   C2 3544.5 (4.821)
  H=4   C1  216.2 (4.285)   C2  231.5 (4.304)
  H=8   C1  224.3 (4.291)   C2  244.5 (4.310)
one-step baseline (single map application, refinement r1 p0.9 temp 0):
  C1 139.6 (3.79)   C2 225.6 (4.02)
best one-step of any DBTM arm (table 1a, on-policy): 131.9 (3.86)
REF
echo "=== $ARM done; tsv at $TSV ==="
