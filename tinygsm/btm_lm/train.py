"""
btm training entry point. dataset (lm / gsm8k / sudoku) is selected by
config.algo.name; tokenizer, dataloader, model class, and eval mode dispatch off it.
"""

import functools
import gc
import json
import os
import sys
import uuid

import fsspec
import hydra
import lightning as L
import numpy as np
import omegaconf
import rich.syntax
import rich.tree
import torch
from tqdm import trange

# ensure btm_lm package and flm modules are importable
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_THIS_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)
_FLM_DIR = os.path.join(_ROOT_DIR, 'flm')
if _FLM_DIR not in sys.path:
    sys.path.insert(0, _FLM_DIR)

torch.load = functools.partial(torch.load, weights_only=False)
torch.serialization.add_safe_globals([
    omegaconf.dictconfig.DictConfig,
    omegaconf.base.ContainerMetadata,
    omegaconf.base.Metadata,
])

omegaconf.OmegaConf.register_new_resolver('cwd', os.getcwd)
omegaconf.OmegaConf.register_new_resolver(
    'device_count', torch.cuda.device_count)
omegaconf.OmegaConf.register_new_resolver('eval', eval)
omegaconf.OmegaConf.register_new_resolver(
    'div_up', lambda x, y: (x + y - 1) // y)

import metrics as flm_metrics
import utils as flm_utils

from btm_lm.algo import (AFM_LM, ATM_LM, AFM_GSM8K, ATM_GSM8K,
                         AFM_Sudoku, ATM_Sudoku,
                         REFINE_ATM_LM, REFINE_ATM_GSM8K, REFINE_ATM_Sudoku)

# dataloader module for the selected dataset, set by main() before any mode runs
flm_dataloader = None


_MODEL_CLASSES = {
    'aflm_lm': AFM_LM, 'atm_lm': ATM_LM,
    'aflm_gsm8k': AFM_GSM8K, 'atm_gsm8k': ATM_GSM8K,
    'aflm_sudoku': AFM_Sudoku, 'atm_sudoku': ATM_Sudoku,
    'refine_atm_lm': REFINE_ATM_LM, 'refine_atm_gsm8k': REFINE_ATM_GSM8K,
    'refine_atm_sudoku': REFINE_ATM_Sudoku,
}


def _dataset_of(config):
    name = config.algo.name
    if name.endswith('_gsm8k'):
        return 'gsm8k'
    if name.endswith('_sudoku'):
        return 'sudoku'
    return 'lm'


def _get_dataloader_module(config):
    ds = _dataset_of(config)
    if ds == 'gsm8k':
        import btm_lm.dataloader_gsm8k as m
        return m
    if ds == 'sudoku':
        import btm_lm.dataloader_sudoku as m
        return m
    import dataloader as m  # flm
    return m


def _get_model_class(config):
    name = config.algo.name
    if name in _MODEL_CLASSES:
        return _MODEL_CLASSES[name]
    raise ValueError(
        f'Unknown algo: {name}. Use one of {sorted(_MODEL_CLASSES)}.')


@L.pytorch.utilities.rank_zero_only
def _print_config(config, resolve=True, save_cfg=True):
    style = 'dim'
    tree = rich.tree.Tree('CONFIG', style=style, guide_style=style)
    for field in config.keys():
        branch = tree.add(field, style=style, guide_style=style)
        section = config.get(field)
        content = str(section)
        if isinstance(section, omegaconf.DictConfig):
            content = omegaconf.OmegaConf.to_yaml(section, resolve=resolve)
        branch.add(rich.syntax.Syntax(content, 'yaml'))
    rich.print(tree)
    if save_cfg:
        with fsspec.open(
                f'{config.checkpointing.save_dir}/config_tree.txt', 'w') as f:
            rich.print(tree, file=f)


@L.pytorch.utilities.rank_zero_only
def _print_batch(train_ds, valid_ds, tokenizer, k=64):
    for dl_type, dl in [('train', train_ds), ('valid', valid_ds)]:
        print(f'Printing {dl_type} dataloader batch.')
        batch = next(iter(dl))
        print('Batch input_ids.shape', batch['input_ids'].shape)
        first = batch['input_ids'][0, :k]
        print(f'First {k} tokens:', tokenizer.decode(first))


def _load_from_checkpoint(model_cls, config, tokenizer):
    return model_cls.load_from_checkpoint(
        config.eval.checkpoint_path,
        tokenizer=tokenizer, config=config, weights_only=False)


def _train(model_cls, config, logger, tokenizer):
    logger.info('Starting BTM Training.')
    wandb_logger = None
    if config.get('wandb', None) is not None:
        wid = config.wandb.get('id')
        if not wid or len(str(wid)) > 16:
            wid = str(uuid.uuid4().hex[:8])
        config.wandb.id = wid
        if config.wandb.get('name'):
            config.wandb.name = f'{config.wandb.name}_{wid}'
        wandb_logger = L.pytorch.loggers.WandbLogger(
            config=omegaconf.OmegaConf.to_object(config),
            **config.wandb)

    ckpt_path = None
    if (config.checkpointing.resume_from_ckpt
            and config.checkpointing.resume_ckpt_path is not None):
        ckpt_path = config.checkpointing.resume_ckpt_path
        # the existence check used to be part of this condition, so a typo'd or
        # not-yet-written path fell through to ckpt_path=None and fit() began at
        # step 0 with no symptom but a loss curve that starts over.
        if not flm_utils.fsspec_exists(ckpt_path):
            raise FileNotFoundError(
                f'checkpointing.resume_from_ckpt=true but no checkpoint at '
                f'{ckpt_path}. last.ckpt is only written by a callback with '
                f'save_last=true; on a monitored callback that fires only when '
                f'its top-k save fires, so last.ckpt freezes at the last '
                f'improvement. put save_last on checkpoint_every_n_steps, or '
                f'point resume_ckpt_path at a specific {{epoch}}-{{step}}.ckpt.')

    callbacks = []
    if 'callbacks' in config:
        for _, cb in config.callbacks.items():
            callbacks.append(hydra.utils.instantiate(cb))

    train_ds, valid_ds = flm_dataloader.get_dataloaders(config, tokenizer)
    _print_batch(train_ds, valid_ds, tokenizer)

    if config.training.finetune_path != '':
        assert flm_utils.fsspec_exists(config.training.finetune_path)
        # head_only adds a fresh phi absent from the pinned ckpt, so its keys
        # are expected to be missing.
        strict = not bool(
            omegaconf.OmegaConf.select(config, 'algo.head_only'))
        model = model_cls.load_from_checkpoint(
            config.training.finetune_path,
            tokenizer=tokenizer, config=config, weights_only=False,
            strict=strict)
    else:
        model = model_cls(config, tokenizer=tokenizer)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    param = omegaconf.OmegaConf.select(config, 'algo.parameterization')
    logger.info(f'Model: {n_params:.1f}M parameters ({config.algo.name}'
                + (f', {param}' if param else '') + ')')

    trainer = hydra.utils.instantiate(
        config.trainer,
        default_root_dir=os.getcwd(),
        callbacks=callbacks,
        strategy=hydra.utils.instantiate(config.strategy),
        logger=wandb_logger)
    # torch 2.6+ defaults torch.load to weights_only=True, and lightning passes
    # that default straight through, so resuming dies unpickling the hydra
    # config stored in hyper_parameters ("Unsupported global: typing.Any").
    # these are our own checkpoints; the finetune path above already loads them
    # the same way.
    trainer.fit(model, train_ds, valid_ds, ckpt_path=ckpt_path,
                weights_only=False)


def _generate_samples(model_cls, config, logger, tokenizer):
    logger.info('Starting BTM Sample Eval.')
    model = _load_from_checkpoint(model_cls, config, tokenizer)
    # load_from_checkpoint leaves the module on cpu and no trainer moves it in
    # this mode, so place it like the gsm8k/sudoku eval paths do (before the ema
    # shadow params follow model.device below).
    model.to('cuda' if torch.cuda.is_available() else 'cpu')

    # on_load_checkpoint defers ema application to on_train_start, which never
    # fires in sample_eval mode, so apply the pending ema state here.
    if (model.ema is not None
            and getattr(model, '_pending_ema_state', None) is not None):
        model.ema.load_state_dict(model._pending_ema_state)
        model._pending_ema_state = None
    if model.ema is not None:
        model.ema.move_shadow_params_to_device(model.device)

    final_eval_model = getattr(
        config.eval, 'gen_ppl_eval_model_name_or_path', 'gpt2-large')
    model.metrics = flm_metrics.Metrics(
        gen_ppl_eval_model_name_or_path=final_eval_model,
        eval_ppl_batch_size=getattr(
            config.eval, 'perplexity_batch_size', 8))
    # torchmetrics states are built on cpu; the samples and nlls come from
    # model.device, and the val path does the same move before updating.
    model.metrics.to(model.device)
    model.metrics.gen_ppl.reset()
    model.metrics.sample_entropy.reset()
    if config.eval.disable_ema:
        model.ema = None

    dump_per_sample = config.eval.get('dump_per_sample_metrics', False)

    all_samples = []
    per_sample_entropy = []
    for _ in range(config.sampling.num_sample_batches):
        samples = model.restore_model_and_sample(
            num_steps=config.sampling.steps)
        model.metrics.record_entropy(samples)
        if dump_per_sample:
            for sample in samples:
                _, counts = torch.unique(
                    sample, return_counts=True, sorted=False)
                per_sample_entropy.append(torch.special.entr(
                    counts.float() / counts.sum()).sum().item())
        text_samples = model.tokenizer.batch_decode(samples)
        model.metrics.record_generative_perplexity(
            text_samples, config.model.length,
            retokenize=True, device=model.device)
        all_samples.extend(list(text_samples))

    gen_ppl = model.metrics.gen_ppl.compute().item()
    entropy = model.metrics.sample_entropy.compute().item()
    print(f'Generative perplexity: {gen_ppl}')
    print(f'Sample entropy: {entropy}')

    per_sample_ppl = []
    if dump_per_sample:
        # per-sample gen_ppl: reuse the aggregate metric, reset per sample so
        # compute() returns that single sample's token-averaged perplexity.
        for text in all_samples:
            model.metrics.gen_ppl.reset()
            model.metrics.record_generative_perplexity(
                [text], config.model.length,
                retokenize=True, device=model.device)
            per_sample_ppl.append(model.metrics.gen_ppl.compute().item())

    out_path = config.eval.generated_samples_path
    payload = {
        'generative_ppl': gen_ppl,
        'entropy': entropy,
        'generated_seqs': all_samples,
    }
    if dump_per_sample:
        payload['per_sample_ppl'] = per_sample_ppl
        payload['per_sample_entropy'] = per_sample_entropy
    with fsspec.open(out_path, 'w') as f:
        json.dump(payload, f, indent=4)
    print(f'Samples saved at: {out_path}')


def _eval_ppl(model_cls, config, logger, tokenizer):
    logger.info('Starting BTM Perplexity Eval.')
    model = _load_from_checkpoint(model_cls, config, tokenizer)
    if config.eval.disable_ema:
        model.ema = None
    wandb_logger = None
    if config.get('wandb', None) is not None:
        wandb_logger = L.pytorch.loggers.WandbLogger(
            config=omegaconf.OmegaConf.to_object(config),
            **config.wandb)
    callbacks = []
    if 'callbacks' in config:
        for _, cb in config.callbacks.items():
            callbacks.append(hydra.utils.instantiate(cb))
    trainer = hydra.utils.instantiate(
        config.trainer,
        default_root_dir=os.getcwd(),
        callbacks=callbacks,
        strategy=hydra.utils.instantiate(config.strategy),
        logger=wandb_logger)
    _, valid_ds = flm_dataloader.get_dataloaders(
        config, tokenizer, skip_train=True, valid_seed=config.seed)
    trainer.validate(model, valid_ds)


def _pad_prefix_batch(id_lists, device):
    """pad 1d id tensors to (b, max_len), return padded and lengths."""
    lengths = torch.tensor(
        [len(ids) for ids in id_lists], device=device)
    max_len = int(lengths.max())
    padded = torch.zeros(
        len(id_lists), max_len, dtype=torch.long, device=device)
    for i, ids in enumerate(id_lists):
        padded[i, :len(ids)] = ids.to(device)
    return padded, lengths


@torch.no_grad()
def _gsm8k_eval(model_cls, config, logger, tokenizer):
    """gsm8k test-set accuracy via prefix-conditioned sampling. the generated
    suffix is executed as python by sandbox_gsm8k and checked against the gold answer.
    """
    import btm_lm.sandbox_gsm8k as sandbox_gsm8k
    logger.info('Starting BTM-GSM8K eval.')
    L.seed_everything(config.seed)
    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu')

    model = _load_from_checkpoint(model_cls, config, tokenizer)
    if (model.ema is not None
            and getattr(model, '_pending_ema_state', None) is not None):
        model.ema.load_state_dict(model._pending_ema_state)
        model._pending_ema_state = None
    if model.ema is not None:
        model.ema.move_shadow_params_to_device(device)
    if config.eval.disable_ema:
        model.ema = None
    model.to(device)
    model._eval_mode()

    dataset = flm_dataloader.get_dataset(config, tokenizer, mode='valid')
    batch_size = config.loader.eval_batch_size
    output_dir = config.gsm8k.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # self-consistency: draw K samples per question, majority-vote on the
    # executed answer. K=1 reproduces greedy.
    K = int(getattr(config.eval, 'num_samples_per_question', 1))
    responses_by_idx = {i: [] for i in range(len(dataset))}
    # per-round trajectory (sampling.refinement_collect_rounds); pass 0 only.
    rounds_by_idx = {}
    # token-level trace + commit mask, for the refinement figures. the decoded
    # strings above lose token boundaries, and the colouring is per token. kept
    # to the first TRACE_N records because storing every round's ids for all
    # 1319 is ~200MB of json for a figure that needs two of them.
    TRACE_N = 128
    trace_by_idx = {}
    for k_pass in range(K):
        for batch_start in trange(
                0, len(dataset), batch_size,
                desc=f'GSM8K sampling (pass {k_pass + 1}/{K})'):
            indices = list(range(
                batch_start, min(batch_start + batch_size, len(dataset))))
            B = len(indices)
            id_lists = [torch.tensor(dataset[i]['input_ids']) for i in indices]
            padded, lengths = _pad_prefix_batch(id_lists, device)

            samples = model.generate_samples(
                num_samples=B,
                num_steps=config.sampling.steps,
                prefix_tokens=padded,
                prefix_lengths=lengths)

            snaps = getattr(model, '_last_round_ids', None)
            fsnaps = getattr(model, '_last_round_frozen', None)
            for i_local, idx in enumerate(indices):
                prompt_len = int(lengths[i_local])
                generated_ids = samples[i_local, prompt_len:].cpu().tolist()
                response = tokenizer.decode(
                    generated_ids, skip_special_tokens=True)
                responses_by_idx[idx].append(response)
                if snaps and k_pass == 0:
                    rounds_by_idx[idx] = [
                        tokenizer.decode(s[i_local, prompt_len:].tolist(),
                                         skip_special_tokens=True)
                        for s in snaps]
                    if fsnaps and idx < TRACE_N:
                        trace_by_idx[idx] = {
                            'prompt_ids': padded[
                                i_local, :prompt_len].cpu().tolist(),
                            'ids': [s[i_local, prompt_len:].tolist()
                                    for s in snaps],
                            'frozen': [
                                ''.join('1' if b else '0' for b in
                                        f[i_local, prompt_len:].tolist())
                                for f in fsnaps],
                        }
            del samples
            gc.collect()

    records = []
    for idx in range(len(dataset)):
        ex = dataset[idx]
        responses = responses_by_idx[idx]
        records.append({
            'prompt': ex.get('prompt'),
            'response_ground_truth': ex.get('response_ground_truth'),
            'response': responses[0],
            'responses': responses,
        })

    logger.info(f'Total records evaluated: {len(records)} (K={K} samples each)')
    # greedy: sample 0 only (baseline, K=1 equivalent)
    per_sample_correct = np.array([
        int(sandbox_gsm8k.evaluate_samples(
            rec['response'],
            rec['response_ground_truth'],
            timeout_s=config.gsm8k.timeout))
        for rec in records], dtype=np.int32)
    correct = int(per_sample_correct.sum())
    if K > 1:
        sc_correct = int(sum(
            sandbox_gsm8k.majority_correct(
                rec['responses'],
                rec['response_ground_truth'],
                timeout_s=config.gsm8k.timeout)
            for rec in records))
        logger.info(
            f'GSM8K self-consistency@{K} accuracy: '
            f'{sc_correct / max(len(records), 1) * 100:.2f}% '
            f'({sc_correct}/{len(records)}) | '
            f'greedy: {correct / max(len(records), 1) * 100:.2f}% '
            f'({correct}/{len(records)})')
    if config.gsm8k.bootstrap_size > 1:
        rng = np.random.default_rng(config.seed)
        idx = rng.integers(
            0, len(records),
            size=(config.gsm8k.bootstrap_size, len(records)))
        boot_acc = per_sample_correct[idx].mean(axis=1)
        acc = float(boot_acc.mean())
        acc_se = float(boot_acc.std(ddof=1))
        acc_ci_lo = float(np.percentile(boot_acc, 2.5))
        acc_ci_hi = float(np.percentile(boot_acc, 97.5))
        logger.info(
            f'GSM8K accuracy: {acc * 100:.2f}% '
            f'[{acc_ci_lo * 100:.2f}%, {acc_ci_hi * 100:.2f}%] (95% CI) '
            f'({correct}/{len(records)}, '
            f'bootstrap N={config.gsm8k.bootstrap_size})')
    else:
        acc = correct / max(len(records), 1)
        acc_se = 0.0
        acc_ci_lo = acc
        acc_ci_hi = acc
        logger.info(
            f'GSM8K accuracy: {acc * 100:.2f}% '
            f'({correct}/{len(records)})')

    merged_path = os.path.join(output_dir, 'results.json')
    with open(merged_path, 'w') as f:
        json.dump({
            'accuracy': acc,
            'accuracy_se': acc_se,
            'accuracy_ci_lo': acc_ci_lo,
            'accuracy_ci_hi': acc_ci_hi,
            'num_correct': correct,
            'num_total': len(records),
            'records': records,
        }, f, indent=2)
    logger.info(f'Results saved to {merged_path}')

    if rounds_by_idx:
        rounds_path = os.path.join(output_dir, 'rounds.json')
        with open(rounds_path, 'w') as f:
            json.dump({
                'num_total': len(records),
                'records': [{
                    'response_ground_truth': records[i][
                        'response_ground_truth'],
                    'rounds': rounds_by_idx.get(i, []),
                    'trace': trace_by_idx.get(i),
                } for i in range(len(records))],
            }, f)
        logger.info(f'Per-round trajectories saved to {rounds_path}')


@torch.no_grad()
def _sudoku_eval(model_cls, config, logger, tokenizer):
    """sudoku solve-accuracy via prefix-conditioned sampling. the generated
    solution region is compared token-for-token against ground truth (exact match).
    """
    logger.info('Starting BTM-Sudoku eval.')
    L.seed_everything(config.seed)
    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu')

    model = _load_from_checkpoint(model_cls, config, tokenizer)
    if (model.ema is not None
            and getattr(model, '_pending_ema_state', None) is not None):
        model.ema.load_state_dict(model._pending_ema_state)
        model._pending_ema_state = None
    if model.ema is not None:
        model.ema.move_shadow_params_to_device(device)
    if config.eval.disable_ema:
        model.ema = None
    model.to(device)
    model._eval_mode()

    dataset = flm_dataloader.get_dataset(config, tokenizer, mode='valid')
    prompt_len = tokenizer.prompt_len
    batch_size = config.loader.eval_batch_size
    output_dir = config.sudoku.output_dir
    os.makedirs(output_dir, exist_ok=True)

    records = []
    num_correct = 0
    for batch_start in trange(
            0, len(dataset), batch_size, desc='Sudoku eval'):
        indices = list(range(
            batch_start, min(batch_start + batch_size, len(dataset))))
        # all sudoku examples share length 180, no padding needed
        batch = torch.stack(
            [dataset[i]['input_ids'] for i in indices]).to(device)
        B = batch.shape[0]
        prefix = batch[:, :prompt_len]
        lengths = torch.full((B,), prompt_len, device=device)

        samples = model.generate_samples(
            num_samples=B,
            num_steps=config.sampling.steps,
            prefix_tokens=prefix,
            prefix_lengths=lengths)

        gt = batch[:, prompt_len:].cpu()
        gen = samples[:, prompt_len:].cpu()
        correct = (gen == gt).all(dim=1)
        num_correct += int(correct.sum())
        for i in range(B):
            records.append({
                'generated': tokenizer.decode(gen[i].tolist()),
                'ground_truth': tokenizer.decode(gt[i].tolist()),
                'correct': bool(correct[i]),
            })
        del samples
        gc.collect()

    total = len(records)
    acc = num_correct / max(total, 1)
    logger.info(
        f'Sudoku accuracy: {num_correct}/{total} ({acc * 100:.2f}%)')

    merged_path = os.path.join(output_dir, 'results.json')
    with open(merged_path, 'w') as f:
        json.dump({
            'accuracy': acc,
            'num_correct': num_correct,
            'num_total': total,
            'records': records,
        }, f, indent=2)
    logger.info(f'Results saved to {merged_path}')


@hydra.main(version_base=None,
            config_path='configs', config_name='config')
def main(config):
    global flm_dataloader
    L.seed_everything(config.seed)
    _print_config(config, resolve=True, save_cfg=True)

    logger = flm_utils.get_logger(__name__)
    flm_dataloader = _get_dataloader_module(config)
    tokenizer = flm_dataloader.get_tokenizer(config)
    model_cls = _get_model_class(config)

    kwargs = dict(model_cls=model_cls, config=config,
                  tokenizer=tokenizer, logger=logger)

    if config.mode == 'sample_eval':
        _generate_samples(**kwargs)
    elif config.mode == 'ppl_eval':
        _eval_ppl(**kwargs)
    elif config.mode == 'gsm8k_eval':
        _gsm8k_eval(**kwargs)
    elif config.mode == 'sudoku_eval':
        _sudoku_eval(**kwargs)
    else:
        _train(**kwargs)


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    main()
