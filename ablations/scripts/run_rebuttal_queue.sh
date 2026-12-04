#!/bin/bash
# rebuttal job queue (rebuttals/rebuttals_plan.md). each job waits until enough
# gpus are idle (low memory AND low utilization, checked twice) and never shares
# a gpu with a running job.
#
#   e2f_a, e2f_b   E2 matched-entropy frontier on the 100k loss-ablation ckpts
#                  (1 gpu each; same knobs as the paper's table 13)
#   e5_temp        E5 ril fork: soft target temperature 1.0 instead of 0.7
#   e5_coupling    E5 ril fork: independent coupling (ot off)
#   e5_k2          E5 ril fork: teacher rounds k=2 instead of 4 (depths 0,1:
#                  the code requires depths < k)
#                  (2 gpus each; resume the commit run at 100k, the step its
#                  distillation starts, and train to 150k on its own schedule)
#   e34            E3 iteration diagnostics + E4 residual vs quality (1 gpu)
#
# usage: nohup bash scripts/run_rebuttal_queue.sh > logs/rebuttal_queue.log 2>&1 &
# env: JOBS (default all, in the order above), POLL_SECS, FREE_MIB, IDLE_UTIL

SCRIPT_LOC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CHECKPOINT_ROOT=${DBTM_ABLATION_CHECKPOINTS:-$SCRIPT_LOC/../checkpoints/ablations}
CHECKPOINT_ROOT=$(realpath -m -- "$CHECKPOINT_ROOT")
PY=${PYTHON:-python}
JOBS="${JOBS:-e2f_a e2f_b e5_temp e5_coupling e5_k2 e34}"
POLL_SECS="${POLL_SECS:-120}"
FREE_MIB="${FREE_MIB:-2000}"
IDLE_UTIL="${IDLE_UTIL:-10}"
LOG_LOC=$SCRIPT_LOC/logs/$(date +%Y-%m-%d)
mkdir -p $LOG_LOC
cd $SCRIPT_LOC

CK=$CHECKPOINT_ROOT/atm_lm
COMMIT_RUN=atm_lm_lm1b-wrap_iterdistill_commit_soft0.7_k4_ref5000_d4all_dl1.0@100000+50000_noteacher_gate4.0_anchor0.75_bs128_2026-08-08_14-27-23
declare -A E2CK=(
  [C2FIN]=$CK/atm_lm_lm1b-wrap_Cref_C2_schedclean_context_ref8x0.9_lwtrue_sig1.0_anchor0.75_bl1.0_al1.0_consadaptive_epce_tp0.5_epp0.5_bs128_2026-07-10_20-06-09/1-100000.ckpt
  [E2B]=$CK/atm_lm_lm1b-wrap_E2_B_transportoff_schedclean_context_bs128_2026-11-08_05-43-41/1-100000.ckpt
  [E2C]=$CK/atm_lm_lm1b-wrap_E2_C_transportoff_anchor0_schedclean_context_bs128_2026-11-08_05-46-55/1-100000.ckpt
  [E2D]=$CK/atm_lm_lm1b-wrap_E2_D_noanchor_schedclean_context_bs128_2026-11-08_05-46-55/1-100000.ckpt
  [E2E]=$CK/atm_lm_lm1b-wrap_E2_E_anchor0.82_schedclean_context_bs128_2026-11-08_05-46-55/1-100000.ckpt
)

CLAIMED=""

idle_gpus() {
    # idle = below FREE_MIB and IDLE_UTIL on two samples 30s apart, unclaimed
    local a b
    a=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
        | awk -F', ' -v m=$FREE_MIB -v u=$IDLE_UTIL '$2<m && $3<u {print $1}' | tr '\n' ' ')
    sleep 30
    b=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
        | awk -F', ' -v m=$FREE_MIB -v u=$IDLE_UTIL '$2<m && $3<u {print $1}' | tr '\n' ' ')
    for g in $a; do
        if [[ " $b " == *" $g "* ]] && [[ " $CLAIMED " != *" $g "* ]]; then echo -n "$g "; fi
    done
}

wait_for() {
    # sets PICKED to n idle gpu indices joined by commas. not called in a
    # subshell, so CLAIMED persists across jobs.
    local n=$1 got
    while true; do
        read -r -a got <<< "$(idle_gpus)"
        if [ "${#got[@]}" -ge "$n" ]; then
            local pick=("${got[@]:0:$n}")
            CLAIMED="$CLAIMED ${pick[*]}"
            PICKED=$(IFS=,; echo "${pick[*]}")
            return
        fi
        echo "$(date '+%F %T') waiting for $n idle gpu(s)"
        sleep "$POLL_SECS"
    done
}

frontier_arm() {
    # one checkpoint, the paper's knobs: prior scale x commit temperature, then
    # repetition penalty. nfe 1-16, 1024 samples, kappa 0.9.
    local gpu=$1 arm=$2 out=$SCRIPT_LOC/scratchpad/e2_frontier
    local extra=algo.pertoken_alpha=true,algo.pertoken_schedule=clean_context,algo.self_stopping=false,algo.schedule_exponent=1.0,algo.interp_schedule=linear,algo.noise_scale=1.0,algo.learned_weighting=true,algo.suppress_pad_logit=true,algo.time_reparam=false
    mkdir -p $out
    for temp in 0.0 0.5 1.0; do
        CUDA_VISIBLE_DEVICES=$gpu $PY scripts/sweep_knob_frontier.py --ckpt ${E2CK[$arm]} \
            --label $arm --knob noise_scale --values 0.6,0.8,1.0,1.2,1.5,2.0 \
            --nfes 1,2,4,8,16 --temp $temp --extra $extra \
            --out $out/${arm}_sigma_T${temp}.json
    done
    CUDA_VISIBLE_DEVICES=$gpu $PY scripts/sweep_knob_frontier.py --ckpt ${E2CK[$arm]} \
        --label $arm --knob repetition_penalty --values 0.5,1.0 \
        --nfes 2,4,8,16 --temp 0.0 --extra $extra \
        --out $out/${arm}_reppen_T0.0.json
}

e5_fork() {
    # $1 gpus, $2 tag, rest: env assignments for sweep_iterdistill_lm1b.sh
    local gpus=$1 tag=$2; shift 2
    env "$@" ARMS=commit GPUS_COMMIT=$gpus RUN_TAG=$tag MAX_STEPS=150000 \
        RESUME_COMMIT=$CK/$COMMIT_RUN/1-100000.ckpt \
        bash scripts/sweep_iterdistill_lm1b.sh \
        lr_scheduler.warmup_t=100000 lr_scheduler.t_initial=900000
}

export PYTHONPATH="$SCRIPT_LOC/flm:$SCRIPT_LOC:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

pids=()
for job in $JOBS; do
    case $job in
      e2f_a)       n=1 ;;
      e2f_b)       n=1 ;;
      e5_*)        n=2 ;;
      e34)         n=1 ;;
      *) echo "unknown job $job"; continue ;;
    esac
    wait_for $n
    gpus=$PICKED
    log=$LOG_LOC/rebuttal_${job}_$(date +%H-%M-%S).log
    echo "$(date '+%F %T') $job on gpus $gpus -> $log"
    case $job in
      e2f_a)       ( for a in C2FIN E2B E2C; do frontier_arm $gpus $a; done ) > $log 2>&1 & ;;
      e2f_b)       ( for a in E2D E2E; do frontier_arm $gpus $a; done ) > $log 2>&1 & ;;
      e5_temp)     e5_fork $gpus e5temp1.0 SOFT_TEMP=1.0 > $log 2>&1 & ;;
      e5_coupling) e5_fork $gpus e5indep OT_COUPLING=false > $log 2>&1 & ;;
      e5_k2)       e5_fork $gpus e5k2 TEACHER_ROUNDS=2 DEPTHS="0 1" > $log 2>&1 & ;;
      e34)         bash scripts/run_e3_e4.sh $gpus > $log 2>&1 & ;;
    esac
    pids+=($!)
    sleep 90
done
echo "$(date '+%F %T') all jobs launched: ${pids[*]}"
wait
