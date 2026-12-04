#!/bin/bash
# paper evaluation for one checkpoint: bash scripts/eval.sh <experiment> <ckpt> [hydra overrides]
# sudoku needs data.difficulty=easy|medium|hard
set -e
EXP=${1:?experiment}
CKPT=${2:?checkpoint}
LM1B="seed=0 eval.batch_size=128 eval.rounds=[1,2,4] sampling.refinement_threshold=0.9 sampling.repetition_penalty=1.0 sampling.refinement_fresh_noise=true"
case $EXP in
  lm1b) KNOBS="$LM1B algo.noise_scale=0.6" ;;
  lm1b_ril) KNOBS="$LM1B algo.noise_scale=1.0" ;;
  sudoku) KNOBS="seed=0 sampling.refinement_threshold=0.999" ;;
  *) KNOBS="seed=1 sampling.refinement_threshold=0.3 sampling.repetition_penalty=1.0" ;;
esac
python -m dbtm.evaluate experiment=$EXP eval.checkpoint_path=$CKPT $KNOBS \
  sampling.temperature=0.0 eval.output_path=$PWD/samples_$EXP.json "${@:3}"
