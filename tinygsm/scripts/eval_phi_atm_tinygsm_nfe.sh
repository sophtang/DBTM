#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ckpt=$(realpath -- "${CKPT:-$root/../checkpoints/tinygsm_dit_dbtm_ril.ckpt}")
output=$(realpath -m -- "${OUT_DIR:-$root/eval/paper_gsm8k}")
python_bin=${PYTHON:-python}
read -r -a rounds <<< "${ROUNDS:-1 2 4 8 16 32 64}"
[[ -f "$ckpt" ]] || { printf 'Missing checkpoint: %s\n' "$ckpt" >&2; exit 1; }

cd "$root"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p "$output"
for nfe in "${rounds[@]}"; do
    "$python_bin" -m btm_lm.train --config-name=config_gsm8k \
        mode=gsm8k_eval algo=paper_gsm8k data=tiny-gsm-sft data.valid=gsm8k_test \
        "data.cache_dir=${DATA_CACHE:-$root/data/cache}" "data.data_path=$root/gsm8k_test.json" \
        "eval.checkpoint_path=$ckpt" "gsm8k.output_dir=$output/nfe_$nfe" \
        seed=1 loader.eval_global_batch_size=32 loader.eval_batch_size=32 loader.num_workers=0 \
        sampling.refinement=true "sampling.refinement_rounds=$nfe" \
        "sampling.refinement_eval_rounds=[$nfe]" "sampling.steps=[$nfe]" \
        sampling.refinement_threshold=0.8 sampling.refinement_fresh_noise=true \
        +sampling.quality_refinement=false eval.num_samples_per_question=1 wandb=null "$@"
done
