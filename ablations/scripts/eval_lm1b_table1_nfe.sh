#!/bin/bash
# lm1b Table 1 grid: NFE (refinement rounds) x commit threshold, on one arm and
# one checkpoint step. selection rule is lowest gen_ppl subject to entropy > 4.
#
# arms (anchor / schedule_exponent / noise_scale):
#   C1         Cref anchor 0.60,  se 1.0, sig 1.0   (stopped @425k)
#   C2FIN      Cref anchor 0.75,  se 1.0, sig 1.0   (final @986k)
#   C3         Cref anchor 0.80,  se 1.0, sig 1.0   (stopped @425k)
#   C4         Cref anchor 0.85,  se 1.0, sig 1.0   (stopped @425k)
#   NOISE12    sharpen anchor 0.75, se 1.0, sig 1.2 (final @1M)
#   C2C1E5     c2 + adaptive_c 1e-5, anchor 0.75    (live, snapshot @775k)
#   C3SE2C1E5  c3se2 + adaptive_c 1e-5, anchor 0.80 (live, snapshot @780k)
#
# distill family. all five share C2FIN's interpolant exactly (anchor 0.75, se
# 1.0, sig 1.0, linear, time_reparam false), verified against their
# config_tree.txt, so they eval under the C2FIN row unchanged:
#   SD         C2FIN finetuned vs its own frozen 8-round sampler (done @100k)
#   ITER8      iterated, ema self-teacher k=8, refresh 5k        (live)
#   D1ONE      iterated, chain=remap, depth [0] mode one         (live)
#   COMMIT     iterated, chain=commit, depths [0-3], soft tau0.7 (live)
#   NONCOMMIT  iterated, chain=remap,  depths [0-3], soft tau0.7 (live)
#
# anchor ablation on the commit arm (sweep_iterdistill_anchor_lm1b.sh, run_ts
# 2026-08-13_10-51-22). four index-aligned runs differing only in anchor_t_min;
# IDA075 is the control that should track COMMIT. nothing before step 150k
# (gate 100k + warmup 50k) carries any distillation signal:
#   IDA060     anchor 0.60 (live)
#   IDA075     anchor 0.75 (live)
#   IDA080     anchor 0.80 (live)
#   IDA085     anchor 0.85 (live)
#
# rebuttal E2 loss ablation (run_e2_loss_ablation.sh), C2 recipe, 100k steps;
# compare at STEP=100000 against C2FIN at the same step:
#   E2B        transport off
#   E2C        transport off, anchor at every t (pure x1 prediction)
#   E2D        no anchor
#   E2E        anchor at the theory t* = 0.82
#
# for the live arms pass a numbered STEP (e.g. STEP=150000 -> 2-150000.ckpt)
# rather than STEP=last: numbered checkpoints are immutable, so the eval cannot
# race the trainer rewriting last.ckpt, and COMMIT/NONCOMMIT at the same STEP is
# the matched-step pair. STEP=best selects on val/gen_ppl, which is 8 sequences
# scored with gpt2-small -- see lang_results.md; it is close to an arbitrary pick.
#
# TEMP defaults to 0.0 = argmax commit, the btm_lm config default and the
# operating point of every rounds x threshold grid in reasoning_results.md.
# temperature 1.0 is stochastic categorical commit and is NOT comparable: on the
# same C2 ckpt it moves r8 from ~79 to ~127 (see the 07-09 temperature grid).
#
# usage:
#   GPU=5 ARM=C2FIN STEP=last bash scripts/eval_lm1b_table1_nfe.sh
set -e

SCRIPT_LOC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
CHECKPOINT_ROOT=${DBTM_ABLATION_CHECKPOINTS:-$SCRIPT_LOC/../checkpoints/ablations}
CHECKPOINT_ROOT=$(realpath -m -- "$CHECKPOINT_ROOT")
PY=${PYTHON:-python}
GPU="${GPU:-5}"
ARM="${ARM:?set ARM}"
STEP="${STEP:-last}"
ROUNDS="${ROUNDS:-1 2 4 8}"
THRESHOLDS="${THRESHOLDS:-0.9 0.99 0.999}"
TEMP="${TEMP:-0.0}"
# within-sequence repetition penalty. 0.0 = the config default and every grid
# written before 08-15; tab:commit-vs-noncommit is at 1.0, which is what carries
# that arm's entropy over the > 4 gate (see scripts/eval_lm1b_reppen_sweep.sh).
# no-op at ROUNDS=1: it counts committed cells and nothing is committed in round 0.
REPPEN="${REPPEN:-0.0}"
OUT_DIR="${OUT_DIR:-$SCRIPT_LOC/scratchpad/lm1b_table1_nfe_T${TEMP}}"
CKROOT="$CHECKPOINT_ROOT/atm_lm"
SNAP="$SCRIPT_LOC/scratchpad/lm1b_table1_snap_0724"

declare -A DIR=(
  [C1]="atm_lm_lm1b-wrap_Cref_C1_schedclean_context_ref8x0.9_lwtrue_sig1.0_anchor0.60_bl1.0_al1.0_consadaptive_epce_tp0.5_epp0.5_bs128_2026-07-10_20-06-09"
  [C2FIN]="atm_lm_lm1b-wrap_Cref_C2_schedclean_context_ref8x0.9_lwtrue_sig1.0_anchor0.75_bl1.0_al1.0_consadaptive_epce_tp0.5_epp0.5_bs128_2026-07-10_20-06-09"
  [C3]="atm_lm_lm1b-wrap_Cref_C3_schedclean_context_ref8x0.9_lwtrue_sig1.0_anchor0.80_bl1.0_al1.0_consadaptive_epce_tp0.5_epp0.5_bs128_2026-07-10_20-06-09"
  [C4]="atm_lm_lm1b-wrap_Cref_C4_schedclean_context_ref8x0.9_lwtrue_sig1.0_anchor0.85_bl1.0_al1.0_consadaptive_epce_tp0.5_epp0.5_bs128_2026-07-10_20-06-09"
  [NOISE12]="atm_lm_lm1b-wrap_sharpen_NOISE12_anchor0.75_a1.0_interplinear_sig1.2_schedclean_context_ref8x0.9_lwtrue_consadaptive_epce_bs128_2026-07-14_04-38-13"
  [C2C1E5]="atm_lm_lm1b-wrap_c2_c1e-5_anchor0.75_consadaptive_epce_bs128_2026-07-18_14-14-31"
  [C3SE2C1E5]="atm_lm_lm1b-wrap_c3se2_c1e-5_anchor0.80_se2_consadaptive_epce_bs128_2026-07-18_14-14-31"
  [SD]="atm_lm_lm1b-wrap_distill_C2FIN_S1xT8_dl1.0_p0.9_gate4.0_anchor0.75_bs128_2026-08-05_15-58-18"
  [ITER8]="atm_lm_lm1b-wrap_iterdistill_C2FIN_T8_ref5000_dall4_dl1.0_p0.9_gate4.0_anchor0.75_bs128_ref5k_2026-08-07_09-39-46"
  [D1ONE]="atm_lm_lm1b-wrap_iterdistill_noncommit_k4_ref5000_d1one_dl1.0@100000+50000_noteacher_gate4.0_anchor0.75_bs128_2026-08-07_11-22-03"
  [COMMIT]="atm_lm_lm1b-wrap_iterdistill_commit_soft0.7_k4_ref5000_d4all_dl1.0@100000+50000_noteacher_gate4.0_anchor0.75_bs128_2026-08-08_14-27-23"
  [NONCOMMIT]="atm_lm_lm1b-wrap_iterdistill_noncommit_soft0.7_k4_ref5000_d4all_dl1.0@100000+50000_noteacher_gate4.0_anchor0.75_bs128_2026-08-08_14-27-23"
  [IDA060]="atm_lm_lm1b-wrap_iterdistill_commit_soft0.7_k4_ref5000_d4all_dl1.0@100000+50000_noteacher_gate4.0_anchor0.60_bs128_2026-08-13_10-51-22"
  [IDA075]="atm_lm_lm1b-wrap_iterdistill_commit_soft0.7_k4_ref5000_d4all_dl1.0@100000+50000_noteacher_gate4.0_anchor0.75_bs128_2026-08-13_10-51-22"
  [IDA080]="atm_lm_lm1b-wrap_iterdistill_commit_soft0.7_k4_ref5000_d4all_dl1.0@100000+50000_noteacher_gate4.0_anchor0.80_bs128_2026-08-13_10-51-22"
  [IDA085]="atm_lm_lm1b-wrap_iterdistill_commit_soft0.7_k4_ref5000_d4all_dl1.0@100000+50000_noteacher_gate4.0_anchor0.85_bs128_2026-08-13_10-51-22"
  [E2B]="atm_lm_lm1b-wrap_E2_B_transportoff_schedclean_context_bs128_2026-11-08_05-43-41"
  [E2C]="atm_lm_lm1b-wrap_E2_C_transportoff_anchor0_schedclean_context_bs128_2026-11-08_05-46-55"
  [E2D]="atm_lm_lm1b-wrap_E2_D_noanchor_schedclean_context_bs128_2026-11-08_05-46-55"
  [E2E]="atm_lm_lm1b-wrap_E2_E_anchor0.82_schedclean_context_bs128_2026-11-08_05-46-55"
)
declare -A ANCHOR=( [C1]=0.60 [C2FIN]=0.75 [C3]=0.80 [C4]=0.85 [NOISE12]=0.75 [C2C1E5]=0.75 [C3SE2C1E5]=0.80 [SD]=0.75 [ITER8]=0.75 [D1ONE]=0.75 [COMMIT]=0.75 [NONCOMMIT]=0.75 [IDA060]=0.60 [IDA075]=0.75 [IDA080]=0.80 [IDA085]=0.85 [E2B]=0.75 [E2C]=0.0 [E2D]=0.75 [E2E]=0.82 )
declare -A SE=(     [C1]=1.0  [C2FIN]=1.0  [C3]=1.0  [C4]=1.0  [NOISE12]=1.0  [C2C1E5]=1.0  [C3SE2C1E5]=2.0  [SD]=1.0  [ITER8]=1.0  [D1ONE]=1.0  [COMMIT]=1.0  [NONCOMMIT]=1.0  [IDA060]=1.0 [IDA075]=1.0 [IDA080]=1.0 [IDA085]=1.0 [E2B]=1.0 [E2C]=1.0 [E2D]=1.0 [E2E]=1.0 )
declare -A NOISE=(  [C1]=1.0  [C2FIN]=1.0  [C3]=1.0  [C4]=1.0  [NOISE12]=1.2  [C2C1E5]=1.0  [C3SE2C1E5]=1.0  [SD]=1.0  [ITER8]=1.0  [D1ONE]=1.0  [COMMIT]=1.0  [NONCOMMIT]=1.0  [IDA060]=1.0 [IDA075]=1.0 [IDA080]=1.0 [IDA085]=1.0 [E2B]=1.0 [E2C]=1.0 [E2D]=1.0 [E2E]=1.0 )
# the two live arms are read from a frozen snapshot (last.ckpt re-saves ~30min)
declare -A SNAPCK=( [C2C1E5]="$SNAP/C2C1E5_last.ckpt" [C3SE2C1E5]="$SNAP/C3SE2C1E5_last.ckpt" )

cd $SCRIPT_LOC
mkdir -p $OUT_DIR
export PYTHONPATH="${SCRIPT_LOC}/flm:${SCRIPT_LOC}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# NOISE_OVERRIDE sets the sampling prior scale sigma independent of the arm's training value
a="${ANCHOR[$ARM]}"; s="${SE[$ARM]}"; n="${NOISE_OVERRIDE:-${NOISE[$ARM]}}"; d="$CKROOT/${DIR[$ARM]}"
case "$STEP" in
  last) ck="${SNAPCK[$ARM]:-$d/last.ckpt}" ;;
  best) ck="$d/best_gen_ppl.ckpt" ;;
  *)    ck=$(ls $d/*-${STEP}.ckpt 2>/dev/null | head -1) ;;
esac
if [ -z "$ck" ] || [ ! -e "$ck" ]; then echo "!! $ARM: no ckpt for step $STEP"; exit 1; fi

TSV="$OUT_DIR/${ARM}_s${STEP}.tsv"
echo -e "arm\tstep\tanchor\tnoise\trounds\tthreshold\ttemp\treppen\tgen_ppl\tentropy" > "$TSV"
for R in $ROUNDS; do
  for P in $THRESHOLDS; do
    log="$OUT_DIR/${ARM}_s${STEP}_r${R}_p${P}.log"
    CUDA_VISIBLE_DEVICES=$GPU $PY -m btm_lm.train \
      mode=sample_eval algo=atm_lm data=lm1b-wrap model=small \
      model.length=128 seed=0 \
      algo.pertoken_alpha=true \
      algo.pertoken_schedule=clean_context \
      algo.self_stopping=false \
      algo.schedule_exponent=$s \
      algo.interp_schedule=linear \
      algo.noise_scale=$n \
      algo.anchor_t_min=$a \
      algo.learned_weighting=true \
      algo.suppress_pad_logit=true \
      algo.time_reparam=false \
      eval.checkpoint_path=$ck \
      eval.gen_ppl_eval_model_name_or_path=gpt2-large \
      loader.eval_batch_size=128 \
      sampling.num_sample_batches=8 \
      sampling.refinement=true \
      sampling.refinement_rounds=$R \
      sampling.refinement_threshold=$P \
      sampling.temperature=$TEMP \
      sampling.repetition_penalty=$REPPEN \
      eval.generated_samples_path=$OUT_DIR/${ARM}_s${STEP}_r${R}_p${P}.json \
      wandb=null > "$log" 2>&1 || { echo "$ARM s$STEP r$R p$P FAILED"; continue; }
    ppl=$(grep -oE "Generative perplexity: [0-9.]+" "$log" | tail -1 | grep -oE "[0-9.]+")
    ent=$(grep -oE "Sample entropy: [0-9.]+" "$log" | tail -1 | grep -oE "[0-9.]+")
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$ARM" "$STEP" "$a" "$n" "$R" "$P" "$TEMP" "$REPPEN" "$ppl" "$ent" | tee -a "$TSV"
  done
done
echo "=== $ARM s$STEP done; tsv at $TSV ==="
