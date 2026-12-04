"""sweep one decode-time knob at fixed temperature, same protocol as
sweep_temp_frontier.py, to see whether it moves the frontier rather than
walking along it.

knobs: noise_scale (the prior std, also used for renoise), or any
sampling.* key (refinement_threshold, refinement_fresh_noise,
refinement_order, refinement_no_floor).

usage:
  CUDA_VISIBLE_DEVICES=0 python scratchpad/sweep_knob_frontier.py \
      --ckpt <path> --label distill --knob noise_scale \
      --values 0.6,0.8,1.0,1.5,2.0 --nfes 1,2 --out scratchpad/frontier/k.json
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "flm")]

import hydra
import lightning as L
import omegaconf

BASE = ['mode=sample_eval', 'algo=atm_lm', 'data=lm1b-wrap', 'model=small',
        'model.length=128', 'seed=0', 'wandb=null',
        'eval.gen_ppl_eval_model_name_or_path=gpt2-large',
        'loader.eval_batch_size=128',
        'sampling.refinement=true',
        'sampling.refinement_rounds=8',
        'sampling.refinement_threshold=0.9',
        'sampling.temperature=0.0']


def parse(v):
    if v in ('true', 'false'):
        return v == 'true'
    try:
        return float(v)
    except ValueError:
        return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--label', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--knob', required=True)
    ap.add_argument('--values', required=True)
    ap.add_argument('--nfes', default='1,2')
    ap.add_argument('--fixed', default='', help='k=v,k=v held across the sweep')
    ap.add_argument('--temp', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--batches', type=int, default=8)
    ap.add_argument('--ppl_batch', type=int, default=8, help='gpt2-large scoring batch')
    ap.add_argument('--extra', default='', help='comma-separated hydra overrides appended to BASE')
    args = ap.parse_args()

    nfes = [int(x) for x in args.nfes.split(',')]
    values = [parse(v) for v in args.values.split(',')]

    extra = [o for o in args.extra.split(',') if o]
    base = BASE
    if any(o.startswith('algo=') for o in extra):
        base = [o for o in BASE if not o.startswith('algo=')]
    with hydra.initialize(version_base=None, config_path='../btm_lm/configs'):
        cfg = hydra.compose(config_name='config',
                            overrides=base + [f'eval.checkpoint_path={args.ckpt}']
                            + extra)
    omegaconf.OmegaConf.set_struct(cfg, False)

    import btm_lm.train as T
    import metrics as flm_metrics
    tok = T._get_dataloader_module(cfg).get_tokenizer(cfg)
    model = T._load_from_checkpoint(T._get_model_class(cfg), cfg, tok)
    if model.ema is not None and getattr(model, '_pending_ema_state', None):
        model.ema.load_state_dict(model._pending_ema_state)
        model._pending_ema_state = None
        model.ema.move_shadow_params_to_device(model.device)
    model = model.to('cuda').eval()
    model.metrics = flm_metrics.Metrics(
        gen_ppl_eval_model_name_or_path='gpt2-large', eval_ppl_batch_size=args.ppl_batch)
    model._refinement_eval_rounds = list(nfes)
    model.config.sampling.temperature = args.temp
    fixed = dict(kv.split('=') for kv in args.fixed.split(',') if kv)
    for k, v in fixed.items():
        if k == 'noise_scale':
            model.noise_scale = float(v)
        else:
            setattr(model.config.sampling, k, parse(v))
    base_sigma = model.noise_scale

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = json.load(open(args.out))['rows'] if os.path.exists(args.out) else []
    done = {(r['nfe'], str(r['value'])) for r in rows}

    for nfe in nfes:
        for val in values:
            if (nfe, str(val)) in done:
                continue
            model.noise_scale = base_sigma
            if args.knob == 'noise_scale':
                model.noise_scale = float(val)
            else:
                setattr(model.config.sampling, args.knob, val)
            t0 = time.time()
            L.seed_everything(args.seed, workers=True)
            model.metrics.gen_ppl.reset()
            model.metrics.sample_entropy.reset()
            for _ in range(args.batches):
                s = model.restore_model_and_sample(num_steps=nfe)
                model.metrics.record_entropy(s)
                model.metrics.record_generative_perplexity(
                    model.tokenizer.batch_decode(s), cfg.model.length,
                    retokenize=True, device=model.device)
            row = {'label': args.label, 'knob': args.knob, 'value': val,
                   'nfe': nfe, 'temp': args.temp,
                   'gen_ppl': model.metrics.gen_ppl.compute().item(),
                   'entropy': model.metrics.sample_entropy.compute().item(),
                   'secs': round(time.time() - t0, 1)}
            rows.append(row)
            print(f"[{args.label}] nfe={nfe} {args.knob}={val!s:<8} "
                  f"ppl={row['gen_ppl']:9.2f}  H={row['entropy']:.3f}  "
                  f"({row['secs']}s)", flush=True)
            with open(args.out, 'w') as f:
                json.dump({'ckpt': args.ckpt, 'rows': rows}, f, indent=2)


if __name__ == '__main__':
    main()
