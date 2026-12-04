"""rebuttal E0: training flops per step for dbtm and the flm/fmlm baseline.

each case builds the real lightning module, runs a few training steps on random
tokens under a minimal trainer, and counts one full step (forward, backward,
optimizer) with FlopCounterMode. flash-attn calls are routed through an einsum
attention with identical flops so the counter sees them. flops scale linearly
in batch, so the step is counted at a small micro-batch and rescaled.

dbtm cases rebuild the model from the saved config of the run that produced the
paper numbers. flm cases compose the config from the lm1b recipe scripts
(flm/scripts/train_lm1b_flm.sh, train_lm1b_fmlm_denoiser.sh); the released
checkpoints come from an older codebase whose config does not load here.

run one case per process (the two codebases register clashing resolvers):
  python scripts/count_train_flops.py --case dbtm_base --out flops_dbtm_base.json
cases: dbtm_base dbtm_transport_off dbtm_selfdistill flm_teacher fmlm_student
       mdlm (config from the 4w3P follow-up mdlm smoke run)
       fmlm_plus (posterior-refinement repo, lm1b, length 128, from-scratch owt recipe)
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

BTM = str(Path(__file__).resolve().parents[1])
CK = Path(os.environ.get('DBTM_ABLATION_CHECKPOINTS', Path(BTM).parent / 'checkpoints/ablations')).resolve()
FLM_CKPT = os.environ.get('FLM_TEACHER_CHECKPOINT', str(CK / 'flm/lm1b_flm.ckpt'))
C2_CKPT = (f'{CK}/atm_lm/atm_lm_lm1b-wrap_Cref_C2_schedclean_context_ref8x0.9'
           '_lwtrue_sig1.0_anchor0.75_bl1.0_al1.0_consadaptive_epce_tp0.5_epp0.5_bs128'
           '_2026-07-10_20-06-09/1-100000.ckpt')
SD_CKPT = (f'{CK}/atm_lm/atm_lm_lm1b-wrap_iterdistill_commit_soft0.7_k4_ref5000'
           '_d4all_dl1.0@100000+50000_noteacher_gate4.0_anchor0.75_bs128'
           '_2026-08-08_14-27-23/2-150000.ckpt')

FLM_TEACHER = [
    'data=lm1b-wrap', 'model=small', 'algo=flm', 'model.length=128',
    'trainer.precision=bf16', 'optim.lr=3e-4', 'algo.double_temb=False',
]
FMLM_STUDENT = [
    'data=lm1b-wrap', 'model=small', 'model.length=128', 'algo=fmlm',
    'algo.double_temb=True', 'algo.learnable_loss_weighting=False',
    'algo.distillation_method=PSD', 'algo.use_mse_loss_psd=False',
    'algo.diagonal_fraction=0.5', 'algo.add_boundary=fixed', 'algo.boundary_prob=32',
    'algo.offdiagonal_sampling=uniform_diff', 'algo.use_simulated_entropy=False',
    'algo.use_ema_for_psd_target=False', f'algo.teacher_path={FLM_CKPT}',
    'algo.initialize_student_from_teacher=True', 'algo.use_teacher_for_D_t_lsd=False',
    'algo.entmax_temp_lsd=2.0', 'algo.backprop_entmax_temp_lsd=False',
    'sampling.noise_removal=uniform_alpha', 'trainer.precision=bf16',
    'optim.lr=3e-4', 'optim.beta2=0.95',
]


PR = os.environ.get('POSTERIOR_REFINEMENT_ROOT', '')
FMLM_PLUS = [
    'data=lm1b-wrap', 'model=small', 'model.length=128', 'algo=fmlm_plus',
    'algo.sample_clean=uniform', 'algo.double_temb=True', 'algo.skip_time_reparam=True',
    'algo.diagonal_fraction=0.5', 'algo.boundary_prob=32', 'algo.add_boundary=True',
    'algo.distillation_method=PSD', 'algo.p_distill=0.0', 'algo.init_teacher_kind=flm_plus',
    'training.antithetic_sampling=True', 'trainer.precision=bf16', 'optim.lr=3e-4',
]
MDLM_CKPT = (f'{CK}/mdlm_lm/mdlm_lm_lm1b-wrap_fu4w3P_M1_phi_bs128_s200000'
             '_smoke2_2026-11-16_21-49-11/best_loss.ckpt')


def patch_flash_attn():
    import flash_attn

    def qkvpacked(qkv, dropout_p=0.0, causal=False, softcap=0.0, **kw):
        q, k, v = qkv.unbind(2)                                  # (b, s, h, d)
        w = torch.einsum('bihd,bjhd->bhij', q / q.shape[-1] ** 0.5, k)
        if causal:
            w = w.masked_fill(torch.ones_like(w, dtype=torch.bool).triu(1), float('-inf'))
        return torch.einsum('bhij,bjhd->bihd', w.softmax(-1), v)

    def varlen(*a, **kw):
        raise NotImplementedError('varlen flash-attn path hit; counts would miss it')

    flash_attn.flash_attn_qkvpacked_func = qkvpacked
    flash_attn.flash_attn_interface.flash_attn_varlen_qkvpacked_func = varlen


def build(case, micro):
    from omegaconf import OmegaConf
    if case.startswith('dbtm') or case == 'mdlm':
        sys.path[:0] = [f'{BTM}/flm', BTM]
        import btm_lm.train as bt
        ckpt = {'dbtm_selfdistill': SD_CKPT, 'mdlm': MDLM_CKPT}.get(case, C2_CKPT)
        config = torch.load(ckpt, map_location='cpu', weights_only=False,
                            mmap=True)['hyper_parameters']['config']
        OmegaConf.set_struct(config, False)
        if case == 'dbtm_transport_off':
            config.algo.transport_lambda = 0.0
        if case == 'dbtm_selfdistill':
            # distillation active from the first step, at full weight
            config.algo.distill_start_step = 0
            config.algo.distill_warmup_steps = 0
        cls = bt._get_model_class(config)
        global_batch = 128
        import dataloader
    elif case == 'fmlm_plus':
        if not PR:
            raise ValueError('Set POSTERIOR_REFINEMENT_ROOT to the Posterior Refinement checkout')
        os.chdir(PR)
        sys.path[:0] = [PR]
        import main as fm  # registers the resolvers
        import algo
        from hydra import compose, initialize_config_dir
        with initialize_config_dir(config_dir=f'{PR}/configs', version_base=None):
            config = compose(config_name='config', overrides=FMLM_PLUS)
        OmegaConf.set_struct(config, False)
        cls = algo.FMLMPlus
        global_batch = 128
        import dataloader
    else:
        os.chdir(f'{BTM}/flm')
        sys.path[:0] = [f'{BTM}/flm']
        import main as fm  # registers the flm resolvers
        import algo
        from hydra import compose, initialize_config_dir
        overrides = FLM_TEACHER if case == 'flm_teacher' else FMLM_STUDENT
        # the recipe scripts set algo keys this codebase's yaml may not declare
        overrides = ['++' + o if o.startswith('algo.') else o for o in overrides]
        with initialize_config_dir(config_dir=f'{BTM}/flm/configs', version_base=None):
            config = compose(config_name='config', overrides=overrides)
        OmegaConf.set_struct(config, False)
        cls = algo.FLM if case == 'flm_teacher' else algo.FMLM
        global_batch = 512
        import dataloader
    config.loader.global_batch_size = micro
    config.loader.batch_size = micro
    config.loader.eval_batch_size = micro
    config.trainer.devices = 1
    config.trainer.accumulate_grad_batches = 1
    tokenizer = dataloader.get_tokenizer(config)
    model = cls(config, tokenizer=tokenizer)
    return model, config, tokenizer, global_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', required=True)
    ap.add_argument('--micro', type=int, default=32)
    ap.add_argument('--count_at', type=int, default=2)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    args.out = os.path.abspath(args.out)

    patch_flash_attn()
    import lightning as L
    from torch.utils.flop_counter import FlopCounterMode

    model, config, tokenizer, global_batch = build(args.case, args.micro)
    vocab = len(tokenizer)
    length = int(config.model.length)

    class Counter(L.Callback):
        def __init__(self):
            self.mode, self.flops, self.by_op, self.secs = None, None, None, None

        def on_train_batch_start(self, trainer, pl_module, batch, i):
            if i == args.count_at:
                torch.cuda.synchronize()
                self.t0 = time.time()
                self.mode = FlopCounterMode(display=False)
                self.mode.__enter__()

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, i):
            if i == args.count_at:
                self.mode.__exit__(None, None, None)
                torch.cuda.synchronize()
                self.secs = time.time() - self.t0
                self.flops = self.mode.get_total_flops()
                g = self.mode.get_flop_counts().get('Global', {})
                self.by_op = {str(k): int(v) for k, v in
                              sorted(g.items(), key=lambda kv: -kv[1])}

    data = [{'input_ids': torch.randint(0, vocab, (length,)),
             'attention_mask': torch.ones(length, dtype=torch.long)}
            for _ in range(args.micro * (args.count_at + 2))]
    dl = torch.utils.data.DataLoader(data, batch_size=args.micro)
    counter = Counter()
    trainer = L.Trainer(accelerator='cuda', devices=1, max_steps=args.count_at + 1,
                        precision=config.trainer.precision, logger=False,
                        enable_checkpointing=False, enable_progress_bar=False,
                        limit_val_batches=0, num_sanity_val_steps=0,
                        callbacks=[counter])
    trainer.fit(model, dl)

    per_sample = counter.flops / args.micro
    res = {
        'case': args.case, 'micro': args.micro, 'length': length, 'vocab': vocab,
        'flops_per_step_micro': counter.flops,
        'flops_per_sample': per_sample,
        'global_batch': global_batch,
        'flops_per_step_global': per_sample * global_batch,
        'n_params': sum(p.numel() for p in model.parameters()),
        'n_trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'counted_step_secs_shared_gpu': counter.secs,
        'by_op': counter.by_op,
    }
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'by_op'}, indent=1))


if __name__ == '__main__':
    main()
