#!/bin/bash
# Compute matched-entropy frontiers for the attribution experiments.
# (i)  150k checkpoints of T0, X1, T0ril and the original +ril run: the table r7
#      protocol (prior sigma x commit temperature, then repetition penalty).
# (ii) mdlm 200k (3.40e18 flops, matched to dbtm base 100k at 3.37e18): commit
#      temperature, with and without repetition penalty, under softmax-confidence
#      and learned-quality commitment. the dbtm side is scratchpad/e2_frontier/C2FIN_*.
SCRIPT_LOC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CHECKPOINT_ROOT=${DBTM_ABLATION_CHECKPOINTS:-$SCRIPT_LOC/../checkpoints/ablations}
CHECKPOINT_ROOT=$(realpath -m -- "$CHECKPOINT_ROOT")
SL=$SCRIPT_LOC
PY=${PYTHON:-python}
OUT=${DBTM_ATTRIBUTION_RESULTS:-$SL/scratchpad/fu4w3P_frontier}
mkdir -p "$OUT"
cd $SL
export PYTHONPATH="$SL/flm:$SL"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CK=$CHECKPOINT_ROOT/atm_lm
P=atm_lm_lm1b-wrap_iterdistill_commit_soft0.7_k4_ref5000_d4all_dl1.0@100000+50000_noteacher_gate4.0
declare -A CKPT=(
  [T0]="$CK/${P}_anchor0.75_bs128_fu4w3P_T0_2026-11-16_21-45-52/2-150000.ckpt"
  [X1]="$CK/${P}_anchor0.0_bs128_fu4w3P_X1_2026-11-16_21-45-52/2-150000.ckpt"
  [T0ril]="$CK/${P}_anchor0.75_bs128_fu4w3P_T0ril_2026-11-16_21-45-52/2-150000.ckpt"
  [ORIG]="$CK/${P}_anchor0.75_bs128_2026-08-08_14-27-23/2-150000.ckpt"
)
declare -A GPU=( [T0]="0 1 0 1" [X1]="2 3 2 3" [T0ril]="4 5 4 5" [ORIG]="6 7 6 7" )
PB="--ppl_batch 64"
ATM=algo.pertoken_alpha=true,algo.pertoken_schedule=clean_context,algo.self_stopping=false,algo.schedule_exponent=1.0,algo.interp_schedule=linear,algo.noise_scale=1.0,algo.learned_weighting=true,algo.suppress_pad_logit=true,algo.time_reparam=false

for arm in T0 X1 T0ril ORIG; do
  read -r g0 g1 g2 g3 <<< "${GPU[$arm]}"
  i=0
  for temp in 0.0 0.5 1.0; do
    g=$(eval echo \$g$i); i=$((i+1))
    CUDA_VISIBLE_DEVICES=$g $PY scripts/sweep_knob_frontier.py --ckpt ${CKPT[$arm]} \
      --label $arm --knob noise_scale --values 0.6,0.8,1.0,1.2,1.5,2.0 \
      --nfes 1,2,4,8,16 --temp $temp --extra $ATM $PB \
      --out $OUT/${arm}_sigma_T${temp}.json > $OUT/${arm}_sigma_T${temp}.log 2>&1 &
  done
  CUDA_VISIBLE_DEVICES=$g3 $PY scripts/sweep_knob_frontier.py --ckpt ${CKPT[$arm]} \
    --label $arm --knob repetition_penalty --values 0.5,1.0 \
    --nfes 2,4,8,16 --temp 0.0 --extra $ATM $PB \
    --out $OUT/${arm}_reppen_T0.0.json > $OUT/${arm}_reppen_T0.0.log 2>&1 &
done

M=$CHECKPOINT_ROOT/mdlm_lm/mdlm_lm_lm1b-wrap_fu4w3P_M1_phi_bs128_s790000_2026-11-16_21-55-00/3-200000.ckpt
MD=algo=refine_atm_lm,algo.name=mdlm_lm,algo.learned_weighting=false,algo.ot_coupling=false,algo.quality_lambda=1.0,algo.quality_clean_context=true,+algo.predictor_shared=true,algo.pertoken_alpha=true,algo.pertoken_schedule=clean_context,algo.self_stopping=false,algo.schedule_exponent=1.0,algo.interp_schedule=linear,algo.suppress_pad_logit=true,algo.time_reparam=false
g=0
for q in false true; do
  for rp in 0.0 1.0; do
    CUDA_VISIBLE_DEVICES=$((g % 2 + 6)) $PY scripts/sweep_knob_frontier.py --ckpt $M \
      --label MDLM_q${q} --knob temperature --values 0.0,0.3,0.5,0.6,0.7,0.8,0.9,1.0 \
      --nfes 1,2,4,8,16 --fixed repetition_penalty=$rp $PB \
      --extra $MD,+sampling.quality_refinement=$q \
      --out $OUT/MDLM_q${q}_rp${rp}.json > $OUT/MDLM_q${q}_rp${rp}.log 2>&1 &
    g=$((g + 1))
  done
done
wait
