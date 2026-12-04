"""Training and evaluation entry point for the LM1B ablations."""

import functools
import gc
import json
import os
import sys
import uuid

import fsspec
import hydra
import lightning as L
import omegaconf
import rich.syntax
import rich.tree
import torch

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

from btm_lm.algo import AFM_LM, ATM_LM, MDLM_LM, REFINE_ATM_LM
from btm_lm.algo_selfdistill import ATM_LM as ATM_LM_SD
# atm_lm_sd_phi: the same module's REFINE_ATM_LM, which has both the phi
# quality head and self_distill. quality_lambda on atm_lm_sd is a key nothing
# reads (ATM_LM does not inherit REFINE_ATM).
from btm_lm.algo_selfdistill import REFINE_ATM_LM as REFINE_ATM_LM_SD

# dataloader module for the selected dataset, set by main() before any mode runs
flm_dataloader = None


_MODEL_CLASSES = {
    'aflm_lm': AFM_LM, 'atm_lm': ATM_LM, 'atm_lm_sd': ATM_LM_SD,
    'atm_lm_sd_phi': REFINE_ATM_LM_SD,
    'refine_atm_lm': REFINE_ATM_LM, 'mdlm_lm': MDLM_LM,
}


def _get_dataloader_module(config):
    import dataloader
    return dataloader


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
            and config.checkpointing.resume_ckpt_path is not None
            and flm_utils.fsspec_exists(
                config.checkpointing.resume_ckpt_path)):
        ckpt_path = config.checkpointing.resume_ckpt_path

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
    trainer.fit(model, train_ds, valid_ds, ckpt_path=ckpt_path)


def _generate_samples(model_cls, config, logger, tokenizer):
    logger.info('Starting BTM Sample Eval.')
    model = _load_from_checkpoint(model_cls, config, tokenizer)

    # on_load_checkpoint defers ema application to on_train_start, which never
    # fires in sample_eval mode, so apply the pending ema state here.
    if (model.ema is not None
            and getattr(model, '_pending_ema_state', None) is not None):
        model.ema.load_state_dict(model._pending_ema_state)
        model._pending_ema_state = None
    if model.ema is not None:
        model.ema.move_shadow_params_to_device(model.device)

    # corpus unigram for sampling.refinement_freq_debias, from the train split
    if float(getattr(config.sampling, 'refinement_freq_debias', 0.0)) > 0:
        train_set = flm_dataloader.get_dataset(
            config.data.train, tokenizer, mode='train', wrap=config.data.wrap,
            insert_eos=config.data.insert_train_eos,
            cache_dir=config.data.cache_dir, block_size=config.model.length,
            streaming=config.data.streaming,
            num_proc=config.loader.num_workers, config=config)
        n_rows = int(config.eval.get('freq_debias_rows', 8192))
        ids = torch.as_tensor(train_set[:n_rows]['input_ids']).reshape(-1)
        u = torch.zeros(model.vocab_size).scatter_add_(
            0, ids, torch.ones(ids.numel()))
        model._unigram_logp = (u / u.sum()).clamp(min=1e-12).log().to(
            model.device)
        logger.info(f'freq_debias unigram from {n_rows} train rows, '
                    f'{ids.numel()} tokens, {(u > 0).sum().item()} types')

    final_eval_model = getattr(
        config.eval, 'gen_ppl_eval_model_name_or_path', 'gpt2-large')
    model.metrics = flm_metrics.Metrics(
        gen_ppl_eval_model_name_or_path=final_eval_model,
        eval_ppl_batch_size=getattr(
            config.eval, 'perplexity_batch_size', 8))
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
    elif config.mode == 'train':
        _train(**kwargs)
    else:
        raise ValueError(f'Unknown LM1B ablation mode: {config.mode}')


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    main()
