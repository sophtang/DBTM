#!/bin/bash
# This bulk launcher warm-starts OWT RIL from latest.ckpt.
# For the paper recipe, set training.finetune_path to the base snapshot at
# step 52,500 for owt_lin_ril or step 62,500 for owt_attn_ril.
set -e
python -m dbtm.train experiment=owt_lin hydra.run.dir=outputs/owt_lin
python -m dbtm.train experiment=owt_lin_ril hydra.run.dir=outputs/owt_lin_ril \
  training.finetune_path=$PWD/outputs/owt_lin/checkpoints/latest.ckpt
python -m dbtm.train experiment=owt_attn hydra.run.dir=outputs/owt_attn
python -m dbtm.train experiment=owt_attn_ril hydra.run.dir=outputs/owt_attn_ril \
  training.finetune_path=$PWD/outputs/owt_attn/checkpoints/latest.ckpt
python -m dbtm.train experiment=lm1b hydra.run.dir=outputs/lm1b
python -m dbtm.train experiment=lm1b_ril hydra.run.dir=outputs/lm1b_ril
for d in easy medium hard; do
  python -m dbtm.train experiment=sudoku data.difficulty=$d hydra.run.dir=outputs/sudoku_$d
done
