#!/bin/bash
# iterated self-distillation sweep on lm1b, from scratch with NO teacher
# checkpoint: the teacher is the student's own ema, refreshed every REFRESH
# steps. two arms, 2 gpus each, 1M steps.
#
#   commit     distill_chain=commit, depths [0,1,2,3], mode=all
#              the teacher's states come from the refinement sampler: argmax,
#              freeze, dense elsewhere. deeper states carry hard committed
#              context.
#   noncommit  distill_chain=remap, depths [0,1,2,3], mode=all
#              the teacher's states come from the dense ladder
#              X <- softmax(T(X)): no commit, no freeze, no renoise. nothing is
#              ever decoded to argmax, so the depths differ only by how many map
#              applications they have seen, and every valid cell is supervised.
#
# both arms take the SAME target: softmax(T(x_last)/tau), the teacher's last map
# application (algo.distill_soft). so each arm matches its early depths to its
# own deepest one, and the pair isolates exactly one thing -- whether hard
# committed context in the supervised state is what buys the NFE compression.
#
# why a soft target: the hard target is the teacher's argmax token, which is
# mode-seeking. that is the mechanism behind the direct arm's entropy cost
# (247.1 @ 4.115 -> 112.0 @ 3.950 at NFE 1), and an ema-refreshed teacher
# compounds it every window. the soft target hands the student the teacher's
# runner-up mass instead. tau -> 0 recovers the hard target exactly.
#
# why tau=0.7: distill_temp and sampling.temperature are the SAME operator
# (softmax(z/tau) == p^(1/tau) normalized), so btm_lm/sweep.md reads directly as
# a sweep over the target distribution. on C2FIN at NFE 4 (= TEACHER_ROUNDS, and
# the base map is the right reference for a from-scratch run) the cost of
# tempering accelerates past 0.7: 98.60 @ 4.083 (T=0) -> 103.60 @ 4.092 (0.5) ->
# 113.83 @ 4.108 (0.7) -> 143.06 @ 4.142 (0.9) -> 177.07 @ 4.173 (1.0). 0.7 is
# the last point still inside +15% gen_ppl; the self-distilled arm's NFE 4 column
# puts the same point at +10%. sweep SOFT_TEMP around it before trusting it.
#
# why a start gate: with no teacher checkpoint the teacher IS the student, so
# before DISTILL_START the target would be a near-random map's k-round output.
# that is the configuration that collapsed both trajectory arms (entropy 0.000 in
# 1250 and 1875 steps). the term is held off, then ramped.
#
# why REFRESH matters: within a refresh window the target is fixed, which is what
# keeps the constant map expensive (a constant map scores 0.081 on a live
# self-target vs 6.494 for a healthy map). below ~1k steps the target is
# effectively live and collapses; above ~20k it is stale. 5k default.
#
# base recipe is the Cref C2 arm (the best non-ril lm1b arm on disk:
# 247.1 / 159.9 / 99.1 / 70.1 gen_ppl at NFE 1/2/4/8, entropy > 4 at all four).
#
# usage:
#   bash scripts/sweep_iterdistill_lm1b.sh                 # both arms, gpus 0,1 + 2,3
#   GPUS_COMMIT=4,5 GPUS_NONCOMMIT=6,7 bash scripts/sweep_iterdistill_lm1b.sh
#   ARMS=commit GPUS_COMMIT=0,1 bash scripts/sweep_iterdistill_lm1b.sh
#   MAX_STEPS=2000 EVAL_EVERY=500 RUN_TAG=smoke WANDB=false bash ...
#
# to continue an interrupted arm in place, pass its ckpt and the original RUN_TS
# so CKPT_DIR resolves to the same directory:
#   RUN_TS=2026-08-07_11-22-03 ARMS=commit RESUME_COMMIT=<dir>/last.ckpt bash ...
#
# env: ARMS, GPUS_COMMIT, GPUS_NONCOMMIT, REFRESH, REFRESH_EMA, TEACHER_ROUNDS,
#   DISTILL_START, DISTILL_WARMUP, DISTILL_LAMBDA, DISTILL_SOFT, SOFT_TEMP,
#   BATCH, MICRO, MAX_STEPS, EVAL_EVERY, LR, WANDB, RUN_TAG, RUN_TS,
#   RESUME_COMMIT, RESUME_NONCOMMIT
set -e

SCRIPT_LOC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CHECKPOINT_ROOT=${DBTM_ABLATION_CHECKPOINTS:-$SCRIPT_LOC/../checkpoints/ablations}
CHECKPOINT_ROOT=$(realpath -m -- "$CHECKPOINT_ROOT")
LOG_LOC=$SCRIPT_LOC/logs/$(date +%Y-%m-%d)
DATE=$(date +%m_%d)
RUN_TS="${RUN_TS:-$(date +%Y-%m-%d_%H-%M-%S)}"
PYTHON_EXECUTABLE=${PYTHON:-python}

ARMS="${ARMS:-commit noncommit}"
GPUS_COMMIT="${GPUS_COMMIT:-0,1}"
GPUS_NONCOMMIT="${GPUS_NONCOMMIT:-2,3}"

# ── iterated distillation ────────────────────────────────────────────
TEACHER_ROUNDS="${TEACHER_ROUNDS:-4}"   # k, the teacher's nfe; matches the val grid
REFRESH="${REFRESH:-5000}"              # steps between teacher refreshes
REFRESH_EMA="${REFRESH_EMA:-true}"
DISTILL_LAMBDA="${DISTILL_LAMBDA:-1.0}"
DISTILL_START="${DISTILL_START:-100000}"   # from scratch: hold off ~100k
DISTILL_WARMUP="${DISTILL_WARMUP:-50000}"
DISTILL_THRESHOLD="${DISTILL_THRESHOLD:-0.9}"
# soft teacher target for BOTH arms: softmax(T(x_last)/tau). see the header for
# where 0.7 comes from.
DISTILL_SOFT="${DISTILL_SOFT:-true}"
SOFT_TEMP="${SOFT_TEMP:-0.7}"

# ── arm recipe (Cref C2, from sweep_atm_lm_refinement.sh) ────────────
ANCHOR="${ANCHOR:-0.75}"
PERTOKEN_ALPHA=true
SCHED=clean_context
REFINE=true
REFINE_ROUNDS=8
REFINE_THRESHOLD=0.9
LEARNED_WEIGHTING=true
SUPPRESS_PAD_LOGIT=true
CONSISTENCY_LOSS=adaptive
ENDPOINT_LOSS=ce
TRANSPORT_ADAPTIVE_P=0.5
ENDPOINT_ADAPTIVE_P=0.5
ADAPTIVE_C=1.0
NOISE=1.0
SS=false
A=1.0
BOUNDARY_LAMBDA=1.0
ANCHOR_LAMBDA=1.0
OT_COUPLING="${OT_COUPLING:-true}"
TIME_SCHEDULE=uniform
TIME_REPARAM=false

# ── held fixed ───────────────────────────────────────────────────────
DATA="${DATA:-lm1b-wrap}"
ALGO="atm_lm"
MODEL="${MODEL:-small}"
LENGTH="${LENGTH:-128}"
BATCH="${BATCH:-128}"
MAX_STEPS="${MAX_STEPS:-1000000}"
LR="${LR:-3e-4}"                        # from scratch, not a finetune
EVAL_EVERY="${EVAL_EVERY:-5000}"
ENTROPY_GATE="${ENTROPY_GATE:-4.0}"
WANDB="${WANDB:-false}"
WANDB_ENTITY="${WANDB_ENTITY:-albergo-lab}"

# ===================================================================

cd $SCRIPT_LOC
mkdir -p $LOG_LOC

export PYTHONPATH="${SCRIPT_LOC}/flm:${SCRIPT_LOC}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

pids=()
for ARM in $ARMS; do
    case "$ARM" in
      commit)
        GPUS="$GPUS_COMMIT"
        RESUME_CKPT="${RESUME_COMMIT:-}"
        CHAIN=commit
        DEPTHS="${DEPTHS:-0 1 2 3}"
        DEPTH_MODE=all
        MICRO_DEFAULT=32
        ;;
      noncommit)
        GPUS="$GPUS_NONCOMMIT"
        RESUME_CKPT="${RESUME_NONCOMMIT:-}"
        CHAIN=remap
        DEPTHS="0 1 2 3"
        DEPTH_MODE=all
        MICRO_DEFAULT=32
        ;;
      *) echo "!! ARM must be commit or noncommit, got $ARM"; exit 1 ;;
    esac
    # ARM_MICRO, not MICRO: the loop used to overwrite MICRO with the arm
    # default and unset it afterwards, so an env MICRO=... reached the FIRST
    # arm only and the second silently fell back. this keeps the override
    # applying to every arm.
    ARM_MICRO="${MICRO:-$MICRO_DEFAULT}"
    DEPTH_LIST="[$(echo $DEPTHS | tr ' ' ',')]"
    N_DEPTHS=$(echo $DEPTHS | wc -w)
    NGPU=$(echo $GPUS | tr ',' '\n' | wc -l)

    SOFT_TAG="_hard"
    [ "$DISTILL_SOFT" = "true" ] && SOFT_TAG="_soft${SOFT_TEMP}"
    RUN_NAME="${ALGO}_${DATA}_iterdistill_${ARM}${SOFT_TAG}_k${TEACHER_ROUNDS}_ref${REFRESH}_d${N_DEPTHS}${DEPTH_MODE}_dl${DISTILL_LAMBDA}@${DISTILL_START}+${DISTILL_WARMUP}_noteacher_gate${ENTROPY_GATE}_anchor${ANCHOR}_bs${BATCH}${RUN_TAG:+_$RUN_TAG}"
    CKPT_DIR="$CHECKPOINT_ROOT/${ALGO}/${RUN_NAME}_${RUN_TS}"
    LOG_FILE="${LOG_LOC}/${DATE}_${RUN_NAME}_${RUN_TS}.log"

    if [ "$WANDB" = "true" ]; then
        EXTRA_ARGS="wandb.name=${RUN_NAME} wandb.entity=${WANDB_ENTITY}"
    else
        EXTRA_ARGS="wandb=null"
    fi

    if [ -n "$RESUME_CKPT" ]; then
        [ -e "$RESUME_CKPT" ] || { echo "!! $ARM: resume ckpt missing: $RESUME_CKPT"; exit 1; }
        RESUME_ARGS="checkpointing.resume_from_ckpt=true checkpointing.resume_ckpt_path=${RESUME_CKPT}"
        echo "       resuming from $RESUME_CKPT"
    else
        RESUME_ARGS="checkpointing.resume_from_ckpt=false checkpointing.resume_ckpt_path=${CKPT_DIR}/last.ckpt"
    fi

    echo "[$ARM] gpus=$GPUS (${NGPU}), chain=$CHAIN depths=$DEPTHS mode=$DEPTH_MODE, micro=$ARM_MICRO/device"
    echo "       teacher: NONE (self, ema-refreshed every $REFRESH steps), k=$TEACHER_ROUNDS"
    echo "       target: $([ "$DISTILL_SOFT" = "true" ] && echo "softmax(T(x_last)/${SOFT_TEMP})" || echo "argmax T(x_last) (hard ce)")"
    echo "       distill weight 0 -> $DISTILL_LAMBDA over [$DISTILL_START, $((DISTILL_START+DISTILL_WARMUP))]"
    echo "       val NFE 1/2/4, entropy gate $ENTROPY_GATE, ${MAX_STEPS} steps"
    echo "       log:  $LOG_FILE"
    echo "       ckpt: $CKPT_DIR"

    CUDA_VISIBLE_DEVICES=$GPUS $PYTHON_EXECUTABLE -m btm_lm.train \
        algo=${ALGO} \
        data=${DATA} \
        model=${MODEL} \
        model.length=${LENGTH} \
        algo.pertoken_alpha=${PERTOKEN_ALPHA} \
        algo.pertoken_schedule=${SCHED} \
        algo.self_stopping=${SS} \
        algo.schedule_exponent=${A} \
        algo.anchor_t_min=${ANCHOR} \
        algo.anchor_lambda=${ANCHOR_LAMBDA} \
        algo.boundary_lambda=${BOUNDARY_LAMBDA} \
        algo.learned_weighting=${LEARNED_WEIGHTING} \
        algo.suppress_pad_logit=${SUPPRESS_PAD_LOGIT} \
        algo.consistency_loss=${CONSISTENCY_LOSS} \
        algo.endpoint_loss=${ENDPOINT_LOSS} \
        algo.transport_adaptive_p=${TRANSPORT_ADAPTIVE_P} \
        algo.endpoint_adaptive_p=${ENDPOINT_ADAPTIVE_P} \
        algo.adaptive_c=${ADAPTIVE_C} \
        algo.ot_coupling=${OT_COUPLING} \
        algo.noise_scale=${NOISE} \
        algo.time_schedule=${TIME_SCHEDULE} \
        algo.time_reparam=${TIME_REPARAM} \
        algo.self_distill=true \
        algo.distill_lambda=${DISTILL_LAMBDA} \
        algo.distill_teacher_rounds=${TEACHER_ROUNDS} \
        algo.distill_threshold=${DISTILL_THRESHOLD} \
        algo.distill_depths=${DEPTH_LIST} \
        algo.distill_depth_mode=${DEPTH_MODE} \
        algo.distill_chain=${CHAIN} \
        algo.distill_soft=${DISTILL_SOFT} \
        algo.distill_temp=${SOFT_TEMP} \
        algo.distill_teacher_refresh=${REFRESH} \
        algo.distill_refresh_ema=${REFRESH_EMA} \
        algo.distill_teacher_path=null \
        algo.distill_start_step=${DISTILL_START} \
        algo.distill_warmup_steps=${DISTILL_WARMUP} \
        sampling.refinement=${REFINE} \
        sampling.refinement_rounds=${REFINE_ROUNDS} \
        sampling.refinement_threshold=${REFINE_THRESHOLD} \
        sampling.refinement_fresh_noise=false \
        sampling.temperature=0.0 \
        +sampling.refinement_eval_rounds=[1,2,4] \
        eval.entropy_gate_threshold=${ENTROPY_GATE} \
        ${RESUME_ARGS} \
        lr_scheduler=cosine_decay_warmup \
        trainer.max_steps=${MAX_STEPS} \
        +trainer.enable_progress_bar=false \
        loader.global_batch_size=${BATCH} \
        loader.batch_size=${ARM_MICRO} \
        loader.num_workers=0 \
        optim.lr=${LR} \
        trainer.val_check_interval=${EVAL_EVERY} \
        checkpointing.save_dir=${CKPT_DIR} \
        callbacks.checkpoint_every_n_steps.dirpath=${CKPT_DIR} \
        callbacks.checkpoint_monitor.dirpath=${CKPT_DIR} \
        callbacks.checkpoint_gen_ppl.dirpath=${CKPT_DIR} \
        ${EXTRA_ARGS} \
        "$@" > "${LOG_FILE}" 2>&1 &
    pids+=($!)
    echo "       launched pid ${pids[-1]}"
done

echo "=== ${#pids[@]} run(s) launched: ${pids[*]} ==="
wait "${pids[@]}"

