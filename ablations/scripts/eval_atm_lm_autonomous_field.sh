#!/bin/bash
# same reinterpretation as eval_atm_lm_endpoint_flow.sh, but with the fully
# AUTONOMOUS (time-independent) velocity: integrate dX/ds = X_pred(X) - X over
# a fixed horizon at constant rate (constant time token), instead of the
# denoiser's time-dependent v=(X_pred-X)/(1-t) on a [0,1] grid. gated by
# +sampling.autonomous_field=true -> AFM._generate_endpoint_field.
#
# the relaxation field commits over ~several time constants, so field_horizon
# sets how far the flow reaches the map's fixed point X=X_pred(X); sweep it.
# num_steps fixed at 64 (dt = horizon/64).
#
# loads the atm_lm C1/C2 last.ckpt into AFM_LM via algo=aflm_lm (strict=False:
# keeps backbone+ema). unconditional lm, mode=sample_eval, seed 0, len 128,
# 1024 seqs (eval_batch 128 x 8), gpt2-large. metric = gen_ppl + sample_entropy;
# real lm1b target ~ (entropy 4.33, gen_ppl 85).
#
# usage:
#   GPU=2 bash scripts/eval_atm_lm_autonomous_field.sh
#   GPU=2 HORIZONS="1 4 8" bash scripts/eval_atm_lm_autonomous_field.sh
set -eo pipefail

SCRIPT_LOC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CHECKPOINT_ROOT=$(realpath -m -- "${DBTM_ABLATION_CHECKPOINTS:-$SCRIPT_LOC/../checkpoints/ablations}")
PY=${PYTHON:-python}
GPU="${GPU:-2}"
STEPS="${STEPS:-64}"                     # integration steps (fixed)
HORIZONS="${HORIZONS:-1 4 8}"            # field_horizon sweep
OUT_DIR="${OUT_DIR:-$SCRIPT_LOC/scratchpad/atm_lm_autonomous_field}"

C1="${C1_CHECKPOINT:-$CHECKPOINT_ROOT/atm_lm/atm_lm_lm1b-wrap_Cref_C1_schedclean_context_ref8x0.9_lwtrue_sig1.0_anchor0.70_bl1.0_al1.0_consadaptive_epce_tp0.5_epp0.5_bs128_2026-06-30_10-26-13/last.ckpt}"
C2="${C2_CHECKPOINT:-$CHECKPOINT_ROOT/atm_lm/atm_lm_lm1b-wrap_Cref_C2_schedclean_context_ref8x0.9_lwtrue_sig1.0_anchor0.75_bl1.0_al1.0_consadaptive_epce_tp0.5_epp0.5_bs128_2026-06-30_10-26-13/last.ckpt}"

cd $SCRIPT_LOC
mkdir -p $OUT_DIR
export PYTHONPATH="${SCRIPT_LOC}/flm:${SCRIPT_LOC}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run() {  # $1 arm, $2 ckpt, $3 horizon
  local arm="$1" ckpt="$2" h="$3"
  local out="$OUT_DIR/${arm}_autofield_h${h}_steps${STEPS}.json"
  echo "=== $arm  autonomous field  horizon=$h  steps=$STEPS ==="
  CUDA_VISIBLE_DEVICES=$GPU $PY -m btm_lm.train \
    mode=sample_eval algo=aflm_lm data=lm1b-wrap model=small \
    model.length=128 seed=0 \
    algo.parameterization=endpoint \
    algo.autonomous=true \
    algo.schedule_exponent=1.0 \
    algo.noise_scale=1.0 \
    algo.field_horizon=$h \
    +sampling.autonomous_field=true \
    eval.checkpoint_path=$ckpt \
    eval.gen_ppl_eval_model_name_or_path=gpt2-large \
    loader.eval_batch_size=128 \
    sampling.num_sample_batches=8 \
    sampling.steps=[$STEPS] \
    eval.generated_samples_path=$out \
    wandb=null 2>&1 | grep -E "Generative perplexity|Sample entropy"
}

for H in $HORIZONS; do
  run C1 "$C1" $H
  run C2 "$C2" $H
done
echo "=== done; jsons in $OUT_DIR ==="
