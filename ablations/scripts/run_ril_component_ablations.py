"""controlled lm1b ril component and equal-weight activation ablations."""
import argparse
import concurrent.futures
import datetime as dt
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
CHECKPOINT_ROOT = Path(os.environ.get('DBTM_ABLATION_CHECKPOINTS', ROOT.parent / 'checkpoints/ablations')).resolve()
CHECKPOINT = CHECKPOINT_ROOT / 'atm_lm/atm_lm_lm1b-wrap_iterdistill_commit_soft0.7_k4_ref5000_d4all_dl1.0@100000+50000_noteacher_gate4.0_anchor0.75_bs128_2026-08-08_14-27-23/1-100000.ckpt'
ARMS = {
    'full': (1, 1, 1, 0, 50000),
    'no_commit': (0, 1, 1, 0, 50000),
    'no_ril_quality': (1, 0, 1, 0, 50000),
    'no_self_distill': (1, 1, 0, 0, 50000),
    'base_head': (0, 0, 0, 0, 50000),
    'delay_12k5': (1, 1, 1, 12500, 25000),
    'delay_25k': (1, 1, 1, 25000, 0),
}


def command(arm, output, steps, micro, resume=None, devices=2):
    commit, quality, distill, start, warmup = ARMS[arm]
    # val_check_interval counts micro-batches, so scale it to validate every 5k updates
    accumulate = 128 // (micro * devices)
    ck = output / arm / 'checkpoints'
    args = [
        'algo=refine_atm_lm', 'data=lm1b-wrap', 'model=small', 'model.length=128',
        'seed=1', 'wandb=null', f'training.finetune_path={CHECKPOINT}',
        'algo.pertoken_alpha=true', 'algo.pertoken_schedule=clean_context',
        'algo.self_stopping=false', 'algo.schedule_exponent=1.0',
        'algo.interp_schedule=linear', 'algo.time_reparam=false',
        'algo.noise_scale=1.0', 'algo.anchor_t_min=0.75',
        'algo.anchor_lambda=1.0', 'algo.boundary_lambda=1.0',
        'algo.consistency_loss=adaptive', 'algo.endpoint_loss=ce',
        'algo.transport_adaptive_p=0.5', 'algo.endpoint_adaptive_p=0.5',
        'algo.adaptive_c=1.0', 'algo.learned_weighting=true',
        'algo.ot_coupling=true', 'algo.suppress_pad_logit=true',
        'algo.semigroup_lambda=0.0', 'algo.quality_lambda=1.0',
        'algo.quality_reweight=true', 'algo.quality_clean_context=true',
        'algo.quality_start_step=0', 'algo.quality_warmup_steps=0',
        '+algo.predictor_shared=true', '+algo.refinement_in_loop=true',
        '+algo.ril_lambda=1.0', '+algo.ril_rounds=[2,4,8]',
        '+algo.ril_r_stop_zero_p=0.3', '+algo.ril_rollout_threshold=0.9',
        '+algo.ril_fresh_noise=false', '+algo.ril_ot_coupling=true',
        f'algo.ril_commit_lambda={commit}', f'algo.ril_quality_lambda={quality}',
        f'algo.ril_start_step={start}', f'algo.ril_warmup_steps={warmup}',
        'algo.self_distill=true', f'algo.distill_lambda={distill}',
        'algo.distill_teacher_rounds=4', 'algo.distill_depths=[0,1,2,3]',
        'algo.distill_depth_mode=all', 'algo.distill_chain=commit',
        'algo.distill_soft=true', 'algo.distill_temp=0.7',
        'algo.distill_teacher_refresh=5000', 'algo.distill_refresh_ema=true',
        f'algo.distill_start_step={start}', f'algo.distill_warmup_steps={warmup}',
        'sampling.refinement=true', 'sampling.refinement_rounds=8',
        'sampling.refinement_threshold=0.9', 'sampling.refinement_fresh_noise=false',
        '+sampling.quality_refinement=false',
        '+sampling.refinement_eval_rounds=[1,2,4,8,16]',
        'loader.global_batch_size=128', f'loader.batch_size={micro}',
        'loader.eval_global_batch_size=32', 'loader.eval_batch_size=16',
        'loader.num_workers=0', 'optim.lr=3e-4',
        'lr_scheduler=cosine_decay_warmup', 'lr_scheduler.warmup_t=0',
        'lr_scheduler.t_initial=900000', f'trainer.max_steps={steps}',
        f'trainer.val_check_interval={5000 * accumulate}', '+trainer.check_val_every_n_epoch=null',
        'trainer.num_sanity_val_steps=0', 'trainer.limit_val_batches=4',
        '+trainer.enable_progress_bar=false', 'strategy.find_unused_parameters=true',
        f'checkpointing.save_dir={output / arm}',
        'checkpointing.resume_from_ckpt=false',
        f'callbacks.checkpoint_every_n_steps.dirpath={ck}',
        'callbacks.checkpoint_every_n_steps.every_n_train_steps=5000',
        '+callbacks.checkpoint_every_n_steps.filename="step_{step}"',
        'callbacks.checkpoint_every_n_steps.save_last=true',
        f'callbacks.checkpoint_monitor.dirpath={ck}',
        '~callbacks.checkpoint_gen_ppl',
        'eval.gen_ppl_in_val=false',
        '+callbacks.ril_progress._target_=btm_lm.ril_progress.RILProgress',
        f'+callbacks.ril_progress.path={output / arm / "progress.json"}',
    ]
    if resume is not None:
        path, step = resume
        args += ['training.finetune_path=""',
                 'checkpointing.resume_from_ckpt=true',
                 f'checkpointing.resume_ckpt_path={path}']
        # before the first refresh the teacher is the original checkpoint; at a
        # refresh step it equals the saved ema, which on_train_start copies in
        if step < 5000:
            args.append(f'algo.distill_teacher_path={CHECKPOINT}')
    return [PYTHON, '-u', '-m', 'btm_lm.train', *args]


def evaluate(arm, output, env):
    import torch
    candidates = list((output / arm / 'checkpoints').glob('*.ckpt'))
    if not candidates:
        raise FileNotFoundError(output / arm / 'checkpoints')
    saved = []
    for path in candidates:
        checkpoint = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        saved.append((int(checkpoint['global_step']), path))
        del checkpoint
    step, ck = max(saved, key=lambda item: item[0])
    expected = json.loads((output / 'manifest.json').read_text())['steps']
    if step != expected:
        raise ValueError(f'evaluation requires update {expected}, found {step}')
    extra = ','.join([
        'algo=refine_atm_lm', '+algo.predictor_shared=true',
        'algo.pertoken_alpha=true', 'algo.pertoken_schedule=clean_context',
        'algo.self_stopping=false', 'algo.schedule_exponent=1.0',
        'algo.interp_schedule=linear', 'algo.time_reparam=false',
        'algo.learned_weighting=true', 'algo.suppress_pad_logit=true',
        'sampling.refinement_fresh_noise=false',
    ])
    eval_env = dict(env, CUDA_VISIBLE_DEVICES=env['CUDA_VISIBLE_DEVICES'].split(',')[0])
    for policy in ['false', 'true']:
        label = f'{arm}_phi{policy}'
        sweeps = [('reppen', 'repetition_penalty', '0.0,1.0,1.5,2.0,3.0', '0.0'),
                  ('sigma', 'noise_scale', '0.8,1.0,1.2,1.5,2.0', '0.0'),
                  ('temp05', 'noise_scale', '1.0', '0.5'),
                  ('temp10', 'noise_scale', '1.0', '1.0')]
        for name, knob, values, temp in sweeps:
            target = output / arm / f'{label}_{name}.json'
            cmd = [PYTHON, '-u', str(ROOT / 'scripts/sweep_knob_frontier.py'),
                   '--ckpt', str(ck), '--label', label, '--out', str(target),
                   '--nfes', '1,2,4,8,16', '--knob', knob, '--values', values,
                   '--temp', temp, '--batches', '8', '--seed', '0',
                   '--extra', extra + f',+sampling.quality_refinement={policy}']
            if knob == 'noise_scale':
                cmd += ['--fixed', 'repetition_penalty=1.0']
            with (output / arm / 'evaluation.log').open('a') as log:
                subprocess.run(cmd, cwd=ROOT, env=eval_env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--gpu-groups', default='0,1;2,3;4,6')
    ap.add_argument('--steps', type=int, default=50000)
    ap.add_argument('--micro', type=int, default=16)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--skip-eval', action='store_true')
    args = ap.parse_args()
    output = (args.output or ROOT / 'scratchpad/ril_independent_2026-11-13').resolve()
    output.mkdir(parents=True, exist_ok=True)
    arms = args.arms.split(',')
    for arm in arms:
        if arm not in ARMS:
            ap.error(f'unknown arm {arm}')
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    resumes = {}
    if args.resume:
        import torch
        for arm in arms:
            candidates = list((output / arm / 'checkpoints').glob('*.ckpt'))
            progress = []
            for path in candidates:
                checkpoint = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
                step = int(checkpoint['global_step'])
                del checkpoint
                # the teacher is not saved, so only resume where it can be rebuilt exactly
                if step < 5000 or step % 5000 == 0:
                    progress.append((step, path))
            if not progress:
                raise FileNotFoundError(f'no recovery checkpoint for {arm}')
            step, path = max(progress, key=lambda item: item[0])
            resumes[arm] = (str(path), step)
    manifest = {
        'source_checkpoint': str(CHECKPOINT), 'source_step': 100000,
        'steps': args.steps, 'seed': 1,
        'initialization': 'common map and map EMA; identical new shared head; optimizer reset in every arm',
        'schedule_steps': 'local fine-tuning steps, add 100000 for total map updates',
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'arms': {arm: {'weights_and_gate': ARMS[arm],
                       'command': command(arm, output, args.steps, args.micro, resumes.get(arm))} for arm in arms},
    }
    if args.resume:
        manifest['recovery'] = 'resume optimizer and update count from the newest checkpoint before 5K or at a multiple of 5K; before 5K restore the original frozen teacher, at a refresh step rebuild it from the saved ema; validate every 5K updates'
        manifest['resumed_from'] = resumes
        manifest['micro_batch'] = args.micro
        for name in ['manifest.json', 'status.json']:
            original = output / name
            archived = output / (name + '.before_callback_fix')
            if original.exists() and not archived.exists():
                archived.write_bytes(original.read_bytes())
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    if args.dry_run:
        print(output / 'manifest.json', flush=True)
        return
    jobs = queue.Queue()
    for arm in arms:
        jobs.put(arm)
    lock = threading.Lock()
    state = {}

    def update(arm, **changes):
        with lock:
            state.setdefault(arm, {}).update(changes)
            path = output / 'status.json'
            temp = output / 'status.tmp'
            temp.write_text(json.dumps(state, indent=2))
            temp.replace(path)
            print(arm, changes, flush=True)

    def worker(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus,
                   PYTHONPATH=f'{ROOT}/flm:{ROOT}', TOKENIZERS_PARALLELISM='false',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        while True:
            try:
                arm = jobs.get_nowait()
            except queue.Empty:
                return
            folder = output / arm
            folder.mkdir(exist_ok=True)
            try:
                with (folder / 'training.log').open('a') as log:
                    process = subprocess.Popen(command(arm, output, args.steps, args.micro, resumes.get(arm)),
                                               cwd=ROOT, env=env, stdout=log,
                                               stderr=subprocess.STDOUT)
                    update(arm, state='training', pid=process.pid, gpus=gpus)
                    code = process.wait()
                if code:
                    raise RuntimeError(f'training exit code {code}')
                update(arm, state='trained')
                if not args.skip_eval:
                    update(arm, state='evaluating')
                    evaluate(arm, output, env)
                update(arm, state='complete')
            except Exception as exc:
                update(arm, state='failed', error=str(exc))
            finally:
                jobs.task_done()

    for arm in arms:
        update(arm, state='queued')
    with concurrent.futures.ThreadPoolExecutor() as pool:
        futures = [pool.submit(worker, group) for group in args.gpu_groups.split(';')]
        for future in futures:
            future.result()
    if any(item['state'] == 'failed' for item in state.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
