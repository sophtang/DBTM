#!/bin/bash
# M1 repair loss (rebuttals/iteration_convergence_plan.md). each arm resumes C2
# at 200k (optimizer and lr schedule restored) and trains to 250k with the repair
# loss on, so C2's own 250k checkpoint is the matched no-repair control.
#
#   d1  repair_depth=1   T(sg T(I_t)) -> x1
#   d4  repair_depth=4   T(sg T^k(I_t)) -> x1 for k=1..4
#
# usage: GPU_d1=6 GPU_d4=7 bash scripts/run_m1_repair.sh
# env: ARMS (default "d1 d4"), GPU_d1, GPU_d4, MAX_STEPS, REPAIR_LAMBDA, MICRO, WANDB

SCRIPT_LOC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CHECKPOINT_ROOT=${DBTM_ABLATION_CHECKPOINTS:-$SCRIPT_LOC/../checkpoints/ablations}
CHECKPOINT_ROOT=$(realpath -m -- "$CHECKPOINT_ROOT")
LOG_LOC=$SCRIPT_LOC/logs/$(date +%Y-%m-%d)
DATE=$(date +%m_%d)
RUN_TS="${RUN_TS:-$(date +%Y-%m-%d_%H-%M-%S)}"
PYTHON_EXECUTABLE=${PYTHON:-python}

ARMS="${ARMS:-d1 d4}"
MAX_STEPS="${MAX_STEPS:-250000}"
REPAIR_LAMBDA="${REPAIR_LAMBDA:-1.0}"
MICRO="${MICRO:-64}"                    # global batch stays 128 via accumulation
WANDB="${WANDB:-false}"
WANDB_ENTITY="${WANDB_ENTITY:-sophtang}"
C2=$CHECKPOINT_ROOT/atm_lm/atm_lm_lm1b-wrap_Cref_C2_schedclean_context_ref8x0.9_lwtrue_sig1.0_anchor0.75_bl1.0_al1.0_consadaptive_epce_tp0.5_epp0.5_bs128_2026-07-10_20-06-09/3-200000.ckpt

declare -A DEPTH=( [d1]=1 [d4]=4 )
declare -A GPU=( [d1]="${GPU_d1:-6}" [d4]="${GPU_d4:-7}" )

cd $SCRIPT_LOC
mkdir -p $LOG_LOC

export PYTHONPATH="${SCRIPT_LOC}/flm:${SCRIPT_LOC}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

pids=()
for ARM in $ARMS; do
    RUN_NAME="atm_lm_lm1b-wrap_M1repair_${ARM}_rl${REPAIR_LAMBDA}_fromC2at200k_bs128${RUN_TAG:+_$RUN_TAG}"
    CKPT_DIR="$CHECKPOINT_ROOT/atm_lm/${RUN_NAME}_${RUN_TS}"
    LOG_FILE="${LOG_LOC}/${DATE}_${RUN_NAME}_${RUN_TS}.log"
    if [ "$WANDB" = "true" ]; then
        EXTRA_ARGS="wandb.name=${RUN_NAME} wandb.entity=${WANDB_ENTITY}"
    else
        EXTRA_ARGS="wandb=null"
    fi
    echo "arm $ARM on gpu ${GPU[$ARM]}: repair_depth=${DEPTH[$ARM]} repair_lambda=$REPAIR_LAMBDA"
    echo "  log:  $LOG_FILE"
    echo "  ckpt: $CKPT_DIR"
    CUDA_VISIBLE_DEVICES=${GPU[$ARM]} $PYTHON_EXECUTABLE -m btm_lm.train \
        algo=atm_lm \
        data=lm1b-wrap \
        model=small \
        model.length=128 \
        algo.pertoken_alpha=true \
        algo.pertoken_schedule=clean_context \
        algo.self_stopping=false \
        algo.schedule_exponent=1.0 \
        algo.anchor_t_min=0.75 \
        algo.anchor_lambda=1.0 \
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
        algo.repair_lambda=${REPAIR_LAMBDA} \
        algo.repair_depth=${DEPTH[$ARM]} \
        sampling.refinement=true \
        sampling.refinement_rounds=8 \
        sampling.refinement_threshold=0.9 \
        lr_scheduler=cosine_decay_warmup \
        lr_scheduler.warmup_t=100000 \
        lr_scheduler.t_initial=900000 \
        trainer.max_steps=${MAX_STEPS} \
        +trainer.enable_progress_bar=false \
        loader.global_batch_size=128 \
        loader.batch_size=${MICRO} \
        loader.eval_batch_size=${MICRO} \
        loader.num_workers=0 \
        optim.lr=3e-4 \
        trainer.val_check_interval=5000 \
        checkpointing.resume_from_ckpt=true \
        checkpointing.resume_ckpt_path=${C2} \
        checkpointing.save_dir=${CKPT_DIR} \
        callbacks.checkpoint_every_n_steps.dirpath=${CKPT_DIR} \
        callbacks.checkpoint_monitor.dirpath=${CKPT_DIR} \
        callbacks.checkpoint_gen_ppl.dirpath=${CKPT_DIR} \
        ${EXTRA_ARGS} \
        "$@" > "${LOG_FILE}" 2>&1 &
    pids+=($!)
done
echo "launched ${#pids[@]} arms: ${pids[*]}"
wait
