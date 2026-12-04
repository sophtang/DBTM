#!/bin/bash
# reviewer 4w3P follow-up (i): transport off while retaining ril
# (rebuttals/followup_experiments_plan.md).
#
# each arm resumes a 100k checkpoint (weights, ema, optimizer, global step) and
# runs the reported lm1b +ril stage to 200k exactly as the 08-08 run did:
# sweep_iterdistill_lm1b.sh, commit chain, soft 0.7, k=4, refresh 5k, distill
# gated on at 100k with a 50k ramp. the lr schedule is pinned to the 08-08 run's
# (warmup 100k, cosine over 900k) rather than rescaled to max_steps=200k.
#
#   T0     E2 arm B 100k (transport off)              transport off in ril
#   X1     E2 arm C 100k (transport off, anchor all t) transport off in ril
#   T0ril  08-08 run 100k (transport on)              transport off in ril
#
# usage:  nohup bash scripts/run_followup_transport_ril.sh > logs/followup_transport_ril.log 2>&1 &
# env: ARMS (default "T0 X1 T0ril"), WANDB

set -e

SCRIPT_LOC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CHECKPOINT_ROOT=${DBTM_ABLATION_CHECKPOINTS:-$SCRIPT_LOC/../checkpoints/ablations}
CHECKPOINT_ROOT=$(realpath -m -- "$CHECKPOINT_ROOT")
CK=$CHECKPOINT_ROOT/atm_lm
ARMS="${ARMS:-T0 X1 T0ril}"
export RUN_TS="${RUN_TS:-$(date +%Y-%m-%d_%H-%M-%S)}"

declare -A SRC=(
    [T0]="$CK/atm_lm_lm1b-wrap_E2_B_transportoff_schedclean_context_bs128_2026-11-08_05-43-41/1-100000.ckpt"
    [X1]="$CK/atm_lm_lm1b-wrap_E2_C_transportoff_anchor0_schedclean_context_bs128_2026-11-08_05-46-55/1-100000.ckpt"
    [T0ril]="$CK/atm_lm_lm1b-wrap_iterdistill_commit_soft0.7_k4_ref5000_d4all_dl1.0@100000+50000_noteacher_gate4.0_anchor0.75_bs128_2026-08-08_14-27-23/1-100000.ckpt"
)
declare -A ANCH=( [T0]=0.75 [X1]=0.0 [T0ril]=0.75 )
declare -A GPUS=( [T0]=0,1 [X1]=2,3 [T0ril]=4,5 )

pids=()
for ARM in $ARMS; do
    ARMS=commit GPUS_COMMIT=${GPUS[$ARM]} RESUME_COMMIT=${SRC[$ARM]} \
    ANCHOR=${ANCH[$ARM]} MAX_STEPS=200000 RUN_TAG="fu4w3P_${ARM}" \
    WANDB_ENTITY=sophtang \
    bash "$SCRIPT_LOC"/scripts/sweep_iterdistill_lm1b.sh \
        algo.transport_lambda=0.0 \
        lr_scheduler.warmup_t=100000 \
        lr_scheduler.t_initial=900000 &
    pids+=($!)
    sleep 60
done
wait "${pids[@]}"
