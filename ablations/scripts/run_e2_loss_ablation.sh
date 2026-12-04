#!/bin/bash
# rebuttal E2: loss-term ablation grid on lm1b (rebuttals/rebuttals_plan.md).
# every arm is the C2 recipe (sweep_atm_lm_refinement.sh) with one loss knob
# changed, trained 100k steps and compared against C2's 100k checkpoint (arm A,
# no new run). C2 ran max_steps=1M, so the lr schedule is pinned to its values
# (warmup 100k, cosine over 900k) rather than rescaled to the shorter run.
#
#   B  transport off                  transport_lambda=0
#   C  pure x1 prediction             transport_lambda=0, anchor_t_min=0
#   D  no anchor                      anchor_lambda=0
#   E  anchor at the theory t* = 0.82 anchor_t_min=0.82
#
# each arm takes 2 gpus (ddp, global batch 128 = 2 x 64, same as C2). arms queue
# until 2 gpus are free, so running jobs are never preempted.
#
# usage:  nohup bash scripts/run_e2_loss_ablation.sh > logs/e2_launcher.log 2>&1 &
# env overrides: ARMS (default "B C D E"), MAX_STEPS, WANDB, POLL_SECS, FREE_MIB

set -e

SCRIPT_LOC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CHECKPOINT_ROOT=${DBTM_ABLATION_CHECKPOINTS:-$SCRIPT_LOC/../checkpoints/ablations}
CHECKPOINT_ROOT=$(realpath -m -- "$CHECKPOINT_ROOT")
LOG_LOC=$SCRIPT_LOC/logs/$(date +%Y-%m-%d)
DATE=$(date +%m_%d)
RUN_TS="${RUN_TS:-$(date +%Y-%m-%d_%H-%M-%S)}"
PYTHON_EXECUTABLE=${PYTHON:-python}

ARMS="${ARMS:-B C D E}"
MAX_STEPS="${MAX_STEPS:-100000}"
WANDB="${WANDB:-false}"
WANDB_ENTITY="${WANDB_ENTITY:-sophtang}"
POLL_SECS="${POLL_SECS:-300}"
FREE_MIB="${FREE_MIB:-2000}"            # a gpu counts as free below this usage

declare -A ARM_OVERRIDES=(
    [B]="algo.transport_lambda=0.0 algo.anchor_t_min=0.75 algo.anchor_lambda=1.0"
    [C]="algo.transport_lambda=0.0 algo.anchor_t_min=0.0 algo.anchor_lambda=1.0"
    [D]="algo.transport_lambda=1.0 algo.anchor_t_min=0.75 algo.anchor_lambda=0.0"
    [E]="algo.transport_lambda=1.0 algo.anchor_t_min=0.82 algo.anchor_lambda=1.0"
)
declare -A ARM_TAG=(
    [B]="transportoff"
    [C]="transportoff_anchor0"
    [D]="noanchor"
    [E]="anchor0.82"
)


cd $SCRIPT_LOC
mkdir -p $LOG_LOC

export PYTHONPATH="${SCRIPT_LOC}/flm:${SCRIPT_LOC}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CLAIMED=""

free_pair() {
    # prints two free, unclaimed gpu indices as "i,j", or nothing
    local free=()
    while IFS=', ' read -r idx mem; do
        if [ "$mem" -lt "$FREE_MIB" ] && [[ " $CLAIMED " != *" $idx "* ]]; then
            free+=("$idx")
        fi
    done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
    if [ "${#free[@]}" -ge 2 ]; then
        echo "${free[0]},${free[1]}"
    fi
}

pids=()
for ARM in $ARMS; do
    PAIR=""
    until [ -n "$PAIR" ]; do
        PAIR=$(free_pair)
        if [ -z "$PAIR" ]; then
            echo "$(date '+%F %T') arm $ARM waiting for 2 free gpus"
            sleep "$POLL_SECS"
        fi
    done
    CLAIMED="$CLAIMED ${PAIR/,/ }"

    RUN_NAME="atm_lm_lm1b-wrap_E2_${ARM}_${ARM_TAG[$ARM]}_schedclean_context_bs128"
    CKPT_DIR="$CHECKPOINT_ROOT/atm_lm/${RUN_NAME}_${RUN_TS}"
    LOG_FILE="${LOG_LOC}/${DATE}_${RUN_NAME}_${RUN_TS}.log"
    if [ "$WANDB" = "true" ]; then
        EXTRA_ARGS="wandb.name=${RUN_NAME} wandb.entity=${WANDB_ENTITY}"
    else
        EXTRA_ARGS="wandb=null"
    fi

    echo "$(date '+%F %T') arm $ARM on gpus $PAIR: ${ARM_OVERRIDES[$ARM]}"
    echo "  log:  $LOG_FILE"
    echo "  ckpt: $CKPT_DIR"
    CUDA_VISIBLE_DEVICES=$PAIR $PYTHON_EXECUTABLE -m btm_lm.train \
        algo=atm_lm \
        data=lm1b-wrap \
        model=small \
        model.length=128 \
        algo.pertoken_alpha=true \
        algo.pertoken_schedule=clean_context \
        algo.self_stopping=false \
        algo.schedule_exponent=1.0 \
        algo.boundary_lambda=1.0 \
        algo.learned_weighting=true \
        algo.suppress_pad_logit=true \
        algo.consistency_loss=adaptive \
        algo.endpoint_loss=ce \
        algo.transport_adaptive_p=0.5 \
        algo.endpoint_adaptive_p=0.5 \
        algo.adaptive_c=1.0 \
        algo.ot_coupling=true \
        algo.noise_scale=1.0 \
        algo.time_schedule=uniform \
        algo.time_reparam=false \
        ${ARM_OVERRIDES[$ARM]} \
        sampling.refinement=true \
        sampling.refinement_rounds=8 \
        sampling.refinement_threshold=0.9 \
        lr_scheduler=cosine_decay_warmup \
        lr_scheduler.warmup_t=100000 \
        lr_scheduler.t_initial=900000 \
        trainer.max_steps=${MAX_STEPS} \
        +trainer.enable_progress_bar=false \
        loader.global_batch_size=128 \
        loader.batch_size=64 \
        loader.eval_batch_size=64 \
        loader.num_workers=0 \
        optim.lr=3e-4 \
        trainer.val_check_interval=5000 \
        checkpointing.save_dir=${CKPT_DIR} \
        checkpointing.resume_ckpt_path=${CKPT_DIR}/last.ckpt \
        callbacks.checkpoint_every_n_steps.dirpath=${CKPT_DIR} \
        callbacks.checkpoint_monitor.dirpath=${CKPT_DIR} \
        callbacks.checkpoint_gen_ppl.dirpath=${CKPT_DIR} \
        ${EXTRA_ARGS} \
        "$@" > "${LOG_FILE}" 2>&1 &
    pids+=($!)
    # let the new job allocate memory before the next free check
    sleep 120
done

echo "launched ${#pids[@]} arms: ${pids[*]}"
wait
