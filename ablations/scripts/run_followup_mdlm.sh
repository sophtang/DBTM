#!/bin/bash
# reviewer 4w3P follow-up (ii): masked-diffusion baseline with the dbtm commit
# sampler and quality head (rebuttals/followup_experiments_plan.md).
#
# algo.name=mdlm_lm (btm_lm/algo.py MDLM_LM) on the refine_atm_lm config: the
# same small time-free dit backbone, the standard mdlm nelbo, the shared
# clean-context quality head of the ril component study (detached from the
# trunk), and the threshold-plus-floor refinement sampler with remasking.
# optimizer recipe as the dbtm lm1b runs: lr 3e-4, global batch 128, warmup
# 100k then cosine to MAX_STEPS.
#
# usage:  GPUS=6,7 MAX_STEPS=1090000 nohup bash scripts/run_followup_mdlm.sh &
# env: GPUS, MAX_STEPS, MICRO, WANDB, RUN_TAG, EVAL_EVERY
set -e

SCRIPT_LOC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CHECKPOINT_ROOT=${DBTM_ABLATION_CHECKPOINTS:-$SCRIPT_LOC/../checkpoints/ablations}
CHECKPOINT_ROOT=$(realpath -m -- "$CHECKPOINT_ROOT")
LOG_LOC=$SCRIPT_LOC/logs/$(date +%Y-%m-%d)
DATE=$(date +%m_%d)
RUN_TS="${RUN_TS:-$(date +%Y-%m-%d_%H-%M-%S)}"
PYTHON_EXECUTABLE=${PYTHON:-python}

GPUS="${GPUS:-6,7}"
MAX_STEPS="${MAX_STEPS:-1000000}"
NGPU=$(echo $GPUS | tr ',' '\n' | wc -l)
MICRO="${MICRO:-$((128 / NGPU))}"
EVAL_EVERY="${EVAL_EVERY:-5000}"
WANDB="${WANDB:-false}"
WANDB_ENTITY="${WANDB_ENTITY:-sophtang}"

cd $SCRIPT_LOC
mkdir -p $LOG_LOC

export PYTHONPATH="${SCRIPT_LOC}/flm:${SCRIPT_LOC}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN_NAME="mdlm_lm_lm1b-wrap_fu4w3P_M1_phi_bs128_s${MAX_STEPS}${RUN_TAG:+_$RUN_TAG}"
CKPT_DIR="$CHECKPOINT_ROOT/mdlm_lm/${RUN_NAME}_${RUN_TS}"
LOG_FILE="${LOG_LOC}/${DATE}_${RUN_NAME}_${RUN_TS}.log"
if [ "$WANDB" = "true" ]; then
    EXTRA_ARGS="wandb.name=${RUN_NAME} wandb.entity=${WANDB_ENTITY}"
else
    EXTRA_ARGS="wandb=null"
fi
echo "log:  $LOG_FILE"
echo "ckpt: $CKPT_DIR"

CUDA_VISIBLE_DEVICES=$GPUS $PYTHON_EXECUTABLE -m btm_lm.train \
    algo=refine_atm_lm \
    algo.name=mdlm_lm \
    data=lm1b-wrap \
    model=small \
    model.length=128 \
    algo.pertoken_alpha=true \
    algo.pertoken_schedule=clean_context \
    algo.self_stopping=false \
    algo.schedule_exponent=1.0 \
    algo.interp_schedule=linear \
    algo.time_reparam=false \
    algo.time_schedule=uniform \
    algo.noise_scale=1.0 \
    algo.learned_weighting=false \
    algo.ot_coupling=false \
    algo.suppress_pad_logit=true \
    algo.quality_lambda=1.0 \
    algo.quality_reweight=true \
    algo.quality_clean_context=true \
    algo.quality_start_step=0 \
    algo.quality_warmup_steps=0 \
    +algo.predictor_shared=true \
    algo.self_distill=false \
    sampling.refinement=true \
    sampling.refinement_rounds=8 \
    sampling.refinement_threshold=0.9 \
    sampling.refinement_fresh_noise=false \
    sampling.temperature=0.0 \
    +sampling.quality_refinement=false \
    +sampling.refinement_eval_rounds=[1,2,4,8,16] \
    eval.entropy_gate_threshold=4.0 \
    lr_scheduler=cosine_decay_warmup \
    lr_scheduler.warmup_t=100000 \
    lr_scheduler.t_initial=$((MAX_STEPS - 100000)) \
    trainer.max_steps=${MAX_STEPS} \
    +trainer.enable_progress_bar=false \
    loader.global_batch_size=128 \
    loader.batch_size=${MICRO} \
    loader.eval_batch_size=64 \
    loader.num_workers=0 \
    optim.lr=3e-4 \
    trainer.val_check_interval=${EVAL_EVERY} \
    checkpointing.save_dir=${CKPT_DIR} \
    checkpointing.resume_from_ckpt=true \
    checkpointing.resume_ckpt_path=${CKPT_DIR}/last.ckpt \
    callbacks.checkpoint_every_n_steps.dirpath=${CKPT_DIR} \
    callbacks.checkpoint_monitor.dirpath=${CKPT_DIR} \
    callbacks.checkpoint_gen_ppl.dirpath=${CKPT_DIR} \
    ${EXTRA_ARGS} \
    "$@" > "${LOG_FILE}" 2>&1
