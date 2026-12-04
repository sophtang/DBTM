#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
stage=${1:-}
case "$stage" in
    base)
        options=(trainer.max_steps=180000 algo.semigroup_lambda=0.0
                 algo.quality_token_type_weight=false algo.quality_start_step=5000
                 algo.quality_warmup_steps=10000)
        ;;
    fork)
        ckpt=$(realpath -- "${BASE_CKPT:?Set BASE_CKPT to the step-180000 base checkpoint}")
        [[ -f "$ckpt" ]] || { printf 'Missing checkpoint: %s\n' "$ckpt" >&2; exit 1; }
        options=(trainer.max_steps=250000 "training.finetune_path=$ckpt")
        ;;
    *)
        printf 'Usage: %s {base|fork} [Hydra overrides...]\n' "$0" >&2
        exit 2
        ;;
esac
shift

cd "$root"
export TOKENIZERS_PARALLELISM=false
exec "${PYTHON:-python}" -m btm_lm.train --config-name=config_gsm8k \
    algo=paper_gsm8k data=tiny-gsm-sft wandb=null \
    loader.batch_size=32 loader.eval_global_batch_size=128 loader.num_workers=8 \
    trainer.limit_val_batches=10 'trainer.val_check_interval="${eval:10000 * ${trainer.accumulate_grad_batches}}"' \
    +trainer.check_val_every_n_epoch=null callbacks.checkpoint_every_n_steps.save_top_k=-1 \
    sampling.refinement=true sampling.refinement_threshold=0.7 \
    sampling.refinement_fresh_noise=false sampling.refinement_eval_rounds='[32]' eval.select_steps=32 \
    "${options[@]}" "$@"
