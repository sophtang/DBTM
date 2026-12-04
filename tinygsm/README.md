# TinyGSM / GSM8K

The paper evaluates the TinyGSM DBTM + RIL checkpoint `10-250000.ckpt` on the 1,319 GSM8K test questions. Run these commands from the release root after installing the dependencies in the main README.

## Code layout

This recipe keeps the original trainer and checkpoint layout for conditional program generation. Its data pipeline pins the question prefix, applies the loss to program tokens, and scores final answers with the bundled GSM8K evaluator. The top-level `dbtm` package handles unconditional generation and Sudoku. Keeping the TinyGSM entry points together preserves the published checkpoint and training recipe.

## Evaluate the paper checkpoint

Place the checkpoint at `checkpoints/tinygsm_dit_dbtm_ril.ckpt`. The launcher runs on one visible CUDA GPU. It uses the bundled test set, SmolLM-135M tokenization, EMA weights, seed 1, a batch of 32, and one greedy generation per question. It commits by softmax confidence at threshold 0.8, allows PAD, and redraws noise for uncommitted tokens each round.

```bash
CUDA_VISIBLE_DEVICES=0 bash tinygsm/scripts/eval_phi_atm_tinygsm_nfe.sh
```

Set `ROUNDS=32` to run just the main 32-NFE point. `CKPT`, `OUT_DIR`, `DATA_CACHE` and `PYTHON` override the checkpoint, output directory, cache and Python executable. Each NFE writes `results.json` with the answer counts and generations.

| NFE | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Correct out of 1,319 | 11 | 15 | 75 | 133 | 188 | 221 | 214 |
| Accuracy (%) | 0.83 | 1.14 | 5.69 | 10.08 | 14.25 | 16.76 | 16.22 |

## Train

The training data is downloaded from Hugging Face on the first run. The model trains on the program region including PAD, with a 1% validation split. The paper checkpoint metadata records a global batch of 512, a microbatch of 32, and a constant learning rate of 3e-4 after 2,500 warmup updates. The first stage trains for 180K updates. The fork loads the base model and EMA, restarts the optimizer and step counter, and adds a semigroup loss (weight 0.1) and token-type weighting for the quality head. `250000` in the paper checkpoint filename is the fork's step counter.

```bash
bash tinygsm/scripts/train_paper_gsm8k.sh base
BASE_CKPT=/absolute/path/to/base/checkpoints/7-180000.ckpt \
  bash tinygsm/scripts/train_paper_gsm8k.sh fork
```

The numbered checkpoint names include the epoch. Use the base checkpoint ending in `-180000.ckpt` if your epoch prefix differs. To continue an interrupted stage, pass `checkpointing.resume_from_ckpt=true checkpointing.resume_ckpt_path=/absolute/path/to/checkpoint.ckpt` and the original `hydra.run.dir`. Hydra overrides follow the stage name. For a different device count, set `loader.batch_size` and `trainer.val_check_interval` to maintain the global batch and evaluation cadence.
