#!/bin/bash
# evaluate finished rebuttal runs (rebuttals/rebuttal_responses.md).
#   m1      plain iteration (e3 mode) + frontier: M1 repair d1 @250k
#   c2      plain iteration (e3 mode) + frontier: C2 @250k (no-repair control)
#   e5      frontier: E5 temperature 1.0 @150k, then the commit run @150k (control)
#   e5b     frontier: E5 independent coupling @150k, then E5 k=2 @150k
#   m1d4    plain iteration + frontier: M1 repair d4 @250k
# one frontier = repetition penalty {0,1,1.5,2,3} at sigma 1; sigma {0.8,..,2} at
# reppen 1; commit temperature {0.5,1.0} at sigma 1, reppen 1. kappa 0.9, nfe 1-16.
# usage: JOB=m1 GPU=3 bash scripts/eval_finished_rebuttal.sh
set -e
PY=${PYTHON:-python}
SCRIPT_LOC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CHECKPOINT_ROOT=${DBTM_ABLATION_CHECKPOINTS:-$SCRIPT_LOC/../checkpoints/ablations}
CHECKPOINT_ROOT=$(realpath -m -- "$CHECKPOINT_ROOT")
SL=$SCRIPT_LOC
CK=$CHECKPOINT_ROOT/atm_lm
M1=$CK/atm_lm_lm1b-wrap_M1repair_d1_rl1.0_fromC2at200k_bs128_2026-11-10_13-46-57/4-250000.ckpt
C2=$CK/atm_lm_lm1b-wrap_Cref_C2_schedclean_context_ref8x0.9_lwtrue_sig1.0_anchor0.75_bl1.0_al1.0_consadaptive_epce_tp0.5_epp0.5_bs128_2026-07-10_20-06-09/4-250000.ckpt
M1D4=$CK/atm_lm_lm1b-wrap_M1repair_d4_rl1.0_fromC2at200k_bs128_2026-11-10_13-46-57/4-250000.ckpt
COMMIT=$CK/atm_lm_lm1b-wrap_iterdistill_commit_soft0.7_k4_ref5000_d4all_dl1.0@100000+50000_noteacher_gate4.0_anchor0.75_bs128_2026-08-08_14-27-23/2-150000.ckpt
OUT=$SL/scratchpad/eval_finished
export PYTHONPATH="$SL/flm:$SL:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=$GPU
cd $SL
mkdir -p $OUT
NFES=1,2,4,8,16

resolve_checkpoint() {
    if [[ $# != 1 || ! -f "$1" ]]; then
        printf 'Expected exactly one checkpoint, got: %s\n' "$*" >&2
        return 1
    fi
    printf '%s\n' "$1"
}

frontier() {
    local ck=$1 label=$2
    [[ -f "$ck" ]] || { printf 'Missing checkpoint for %s: %s\n' "$label" "$ck" >&2; return 1; }
    $PY scripts/sweep_knob_frontier.py --ckpt $ck --label $label --nfes $NFES \
        --knob repetition_penalty --values 0.0,1.0,1.5,2.0,3.0 --out $OUT/${label}_reppen.json
    $PY scripts/sweep_knob_frontier.py --ckpt $ck --label $label --nfes $NFES \
        --knob noise_scale --values 0.8,1.0,1.2,1.5,2.0 --fixed repetition_penalty=1.0 \
        --out $OUT/${label}_sigma.json
    for T in 0.5 1.0; do
        $PY scripts/sweep_knob_frontier.py --ckpt $ck --label $label --nfes $NFES \
            --knob noise_scale --values 1.0 --fixed repetition_penalty=1.0 --temp $T \
            --out $OUT/${label}_temp${T}.json
    done
}

case "$JOB" in
  m1) $PY scripts/e3_e4_diagnostics.py --mode e3 --ckpt $M1 --sigma 1.0 --ks 1 2 4 8 16 --out $OUT/m1_iter.json
      frontier $M1 m1 ;;
  c2) $PY scripts/e3_e4_diagnostics.py --mode e3 --ckpt $C2 --sigma 1.0 --ks 1 2 4 8 16 --out $OUT/c2_iter.json
      frontier $C2 c2 ;;
  e5) frontier "$(resolve_checkpoint "$CK"/*iterdistill_commit_soft1.0_k4*e5temp1.0_2026-11-09_18-32-18/2-150000.ckpt)" e5temp
      frontier $COMMIT commit ;;
  e5b) frontier "$(resolve_checkpoint "$CK"/*iterdistill_commit_soft0.7_k4*e5indep_2026-11-10_*/2-150000.ckpt)" e5indep
       frontier "$(resolve_checkpoint "$CK"/*iterdistill_commit_soft0.7_k2*e5k2_2026-11-10_*/2-150000.ckpt)" e5k2 ;;
  m1d4) $PY scripts/e3_e4_diagnostics.py --mode e3 --ckpt $M1D4 --sigma 1.0 --ks 1 2 4 8 16 --out $OUT/m1d4_iter.json
        frontier $M1D4 m1d4 ;;
  *) echo "JOB must be m1, c2, e5, e5b or m1d4"; exit 1 ;;
esac
