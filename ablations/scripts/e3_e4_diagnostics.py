"""rebuttal E3 (why plain map iteration fails) and E4 (fixed-point residual vs
sample quality) on lm1b. see rebuttals/rebuttals_plan.md.

e3, on the sigma=1.2 checkpoint behind table 10:
  1. input statistics (per-position coordinate sum, max coordinate, norm) of
     the interpolant I_t the map trains on vs the iterates T^k(x0) it is fed
  2. how fast plain iteration stops moving (argmax flips between T^k, T^k+1)
  3. gen-ppl of plain iteration vs iteration that re-encodes each output as an
     interpolant, x <- (1-t) z' + t onehot(argmax T(x)), at a fixed t

e4, over the C2 run's checkpoints:
  transport residual E|Idot . grad T(I_t)|^2, boundary residual |T(x1)-x1|^2,
  sampler fixed-point residual (fraction of tokens that change when half of a
  finished nfe-8 sample is renoised and remapped), and gen-ppl / entropy at
  nfe 1 and 8.

usage:
  python scripts/e3_e4_diagnostics.py --mode e3 --out scratchpad/e3/e3.json
  python scripts/e3_e4_diagnostics.py --mode e4 --out scratchpad/e4/e4.json
"""
import argparse
import glob
import json
import os
from pathlib import Path
import re
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "flm")]

import hydra
import lightning as L
import omegaconf

CK = Path(os.environ.get('DBTM_ABLATION_CHECKPOINTS', ROOT.parent / 'checkpoints/ablations')) / 'atm_lm'
NOISE12 = (f'{CK}/atm_lm_lm1b-wrap_sharpen_NOISE12_anchor0.75_a1.0_interplinear_sig1.2'
           '_schedclean_context_ref8x0.9_lwtrue_consadaptive_epce_bs128_2026-07-14_04-38-13/last.ckpt')
C2_DIR = (f'{CK}/atm_lm_lm1b-wrap_Cref_C2_schedclean_context_ref8x0.9_lwtrue_sig1.0'
          '_anchor0.75_bl1.0_al1.0_consadaptive_epce_tp0.5_epp0.5_bs128_2026-07-10_20-06-09')
BASE = ['mode=sample_eval', 'algo=atm_lm', 'data=lm1b-wrap', 'model=small',
        'model.length=128', 'seed=0', 'wandb=null',
        'eval.gen_ppl_eval_model_name_or_path=gpt2-large',
        'loader.global_batch_size=128', 'loader.batch_size=128',
        'loader.eval_batch_size=128', 'sampling.refinement=true',
        'sampling.refinement_rounds=8', 'sampling.refinement_threshold=0.9',
        'sampling.temperature=0.0', 'algo.pertoken_alpha=true',
        'algo.pertoken_schedule=clean_context', 'algo.self_stopping=false',
        'algo.schedule_exponent=1.0', 'algo.interp_schedule=linear',
        'algo.learned_weighting=true', 'algo.suppress_pad_logit=true',
        'algo.time_reparam=false']


def load(ckpt, sigma):
    with hydra.initialize(version_base=None, config_path='../btm_lm/configs'):
        cfg = hydra.compose(config_name='config', overrides=BASE + [
            f'eval.checkpoint_path={ckpt}', f'algo.noise_scale={sigma}'])
    omegaconf.OmegaConf.set_struct(cfg, False)
    import btm_lm.train as T
    import metrics as flm_metrics
    dl = T._get_dataloader_module(cfg)
    tok = dl.get_tokenizer(cfg)
    model = T._load_from_checkpoint(T._get_model_class(cfg), cfg, tok)
    if model.ema is not None and getattr(model, '_pending_ema_state', None):
        model.ema.load_state_dict(model._pending_ema_state)
        model._pending_ema_state = None
        model.ema.move_shadow_params_to_device(model.device)
    model = model.to('cuda')
    # swap in ema once; later store/restore cycles then keep ema weights
    model._eval_mode()
    model.eval()
    model.metrics = flm_metrics.Metrics(
        gen_ppl_eval_model_name_or_path='gpt2-large', eval_ppl_batch_size=8)
    return model, cfg, tok, dl


def val_batches(cfg, tok, dl, n):
    _, valid = dl.get_dataloaders(cfg, tok, skip_train=True, valid_seed=0)
    out = []
    for b in valid:
        out.append(b['input_ids'].cuda())
        if len(out) == n:
            return out
    return out


def T_map(model, X, jvp=False):
    model.eval()
    zeros = torch.zeros(X.shape[0], device=X.device)
    # flash-attn has no forward-mode ad; the jvp path is the one training uses
    return model.forward_net(X, zeros, use_jvp_attn=jvp).softmax(-1)


def stats(X):
    s = X.sum(-1).flatten().float()
    m = X.max(-1).values.flatten().float()
    n = X.norm(dim=-1).flatten().float()
    q = lambda v: [round(v.quantile(p).item(), 4) for p in (0.1, 0.5, 0.9)]
    return {'sum_q10_50_90': q(s), 'max_q10_50_90': q(m), 'norm_q10_50_90': q(n)}


def gen_ppl(model, ids_list, length):
    model.metrics.gen_ppl.reset()
    model.metrics.sample_entropy.reset()
    for ids in ids_list:
        model.metrics.record_entropy(ids)
        model.metrics.record_generative_perplexity(
            model.tokenizer.batch_decode(ids), length, retokenize=True,
            device=model.device)
    return (model.metrics.gen_ppl.compute().item(),
            model.metrics.sample_entropy.compute().item())


@torch.no_grad()
def run_e3(args):
    sigma = args.sigma
    model, cfg, tok, dl = load(args.ckpt, sigma)
    V, Lq = model.vocab_size, model.num_tokens
    x1 = val_batches(cfg, tok, dl, 1)[0]
    X1 = torch.nn.functional.one_hot(x1, V).to(torch.float32)
    res = {'ckpt': args.ckpt, 'sigma': sigma, 'interpolant': {}, 'iterates': {},
           'flip_frac': [], 'step_norm': [], 'gen_ppl': []}
    g = torch.Generator(device='cuda').manual_seed(0)
    z = sigma * torch.randn(X1.shape, device='cuda', generator=g)
    for t in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        res['interpolant'][str(t)] = stats((1 - t) * z + t * X1)
    X = z
    prev = None
    for k in range(1, 9):
        X = T_map(model, X)
        if k in (1, 2, 4, 8):
            res['iterates'][str(k)] = stats(X)
        if prev is not None:
            res['flip_frac'].append(
                (X.argmax(-1) != prev.argmax(-1)).float().mean().item())
            res['step_norm'].append((X - prev).norm(dim=-1).mean().item())
        prev = X
    print('e3 stats done', flush=True)

    def iterate(mode, t_re, k, seed):
        L.seed_everything(seed)
        Z = sigma * torch.randn(128, Lq, V, device='cuda')
        X = T_map(model, Z)
        for _ in range(k - 1):
            if mode == 'plain':
                X = T_map(model, X)
            else:
                oh = torch.nn.functional.one_hot(X.argmax(-1), V).to(X.dtype)
                Zr = sigma * torch.randn_like(X)
                X = T_map(model, (1 - t_re) * Zr + t_re * oh)
        return X.argmax(-1)

    for mode, t_re in [('plain', None), ('reencode', 0.5), ('reencode', 0.75),
                       ('reencode', 0.9)]:
        for k in args.ks:
            t0 = time.time()
            ids = [iterate(mode, t_re, k, s) for s in range(args.batches)]
            ppl, ent = gen_ppl(model, ids, Lq)
            row = {'mode': mode, 't_re': t_re, 'k': k, 'gen_ppl': ppl,
                   'entropy': ent, 'secs': round(time.time() - t0, 1)}
            res['gen_ppl'].append(row)
            print(row, flush=True)
            with open(args.out, 'w') as f:
                json.dump(res, f, indent=1)


def run_e4(args):
    ckpts = sorted(glob.glob(f'{C2_DIR}/*-*.ckpt'),
                   key=lambda p: int(re.search(r'-(\d+)\.ckpt', p).group(1)))
    steps = [int(re.search(r'-(\d+)\.ckpt', p).group(1)) for p in ckpts]
    keep = [(s, p) for s, p in zip(steps, ckpts) if s in args.steps or not args.steps]
    rows = json.load(open(args.out))['rows'] if os.path.exists(args.out) else []
    done = {r['step'] for r in rows}
    for step, ck in keep:
        if step in done:
            continue
        t0 = time.time()
        model, cfg, tok, dl = load(ck, 1.0)
        V, Lq = model.vocab_size, model.num_tokens
        trans, bnd = [], []
        g = torch.Generator(device='cuda').manual_seed(0)
        for x1 in val_batches(cfg, tok, dl, args.res_batches):
            X1 = torch.nn.functional.one_hot(x1, V).to(torch.float32)
            z = torch.randn(X1.shape, device='cuda', generator=g)
            t = torch.rand(X1.shape[0], 1, 1, device='cuda', generator=g)
            I = (1 - t) * z + t * X1
            idot = X1 - z
            with torch.no_grad():
                _, jvp = torch.func.jvp(lambda X: T_map(model, X, jvp=True), (I,), (idot,))
                trans.append((jvp.float() ** 2).sum(-1).mean().item())
                bnd.append(((T_map(model, X1) - X1) ** 2).sum(-1).mean().item())
        row = {'step': step, 'transport_residual': sum(trans) / len(trans),
               'boundary_residual': sum(bnd) / len(bnd)}
        model._refinement_eval_rounds = [1, 8]
        for nfe in (1, 8):
            L.seed_everything(0)
            ids = [model.restore_model_and_sample(num_steps=nfe)
                   for _ in range(args.batches)]
            row[f'gen_ppl_nfe{nfe}'], row[f'entropy_nfe{nfe}'] = gen_ppl(model, ids, Lq)
            if nfe == 8:
                # self-consistency: renoise half the positions of a finished
                # sample, remap, count tokens that change on those positions
                flips = []
                with torch.no_grad():
                    for i in ids:
                        oh = torch.nn.functional.one_hot(i, V).to(torch.float32)
                        m = (torch.rand(i.shape, device=i.device) < 0.5).unsqueeze(-1)
                        X = torch.where(m, model.noise_scale * torch.randn_like(oh), oh)
                        changed = (T_map(model, X).argmax(-1) != i) & m.squeeze(-1)
                        flips.append((changed.sum() / m.sum()).item())
                row['sampler_fixed_point_residual'] = sum(flips) / len(flips)
        row['secs'] = round(time.time() - t0, 1)
        rows.append(row)
        print(row, flush=True)
        with open(args.out, 'w') as f:
            json.dump({'run': C2_DIR, 'rows': rows}, f, indent=1)
        del model
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['e3', 'e4'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batches', type=int, default=8)
    ap.add_argument('--res_batches', type=int, default=4)
    ap.add_argument('--steps', type=int, nargs='*', default=[])
    ap.add_argument('--ckpt', default=NOISE12, help='e3 checkpoint')
    ap.add_argument('--sigma', type=float, default=1.2, help='e3 prior scale')
    ap.add_argument('--ks', type=int, nargs='+', default=[1, 2, 4, 8])
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    run_e3(args) if args.mode == 'e3' else run_e4(args)


if __name__ == '__main__':
    main()
