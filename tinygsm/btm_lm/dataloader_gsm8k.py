"""bfm_gsm8k dataloader wrapper.

Adds tiny_gsm and gsm8k_test dataset paths on top of flm.dataloader;
all other datasets delegate to flm.dataloader unchanged.
"""

import itertools
import json
import logging
import os
from typing import Optional

import datasets
import torch

import dataloader as _flm
import utils as _flm_utils

LOGGER = logging.getLogger(__name__)


def get_tokenizer(config):
    return _flm.get_tokenizer(config)


def get_tiny_gsm_dataset(config, tokenizer):
    """Download, tokenize, and split TinyGSM into [BOS] q sep a [EOS],
    then optionally filter/wrap or pad to block_size.
    """
    mask_tag = 'full' if config.data.train_on_prompt else 'answer_only'
    filter_tag = '_filtered' if config.data.filter_too_long else ''
    wrap_tag = '_wrapped' if config.data.wrap else ''
    train_on_pad = '_train_on_pad' if config.data.train_on_pad else ''
    tokenizer_tag = config.data.tokenizer_name_or_path.replace('/', '__')
    save_dir = (f'{config.data.cache_dir}/tiny_gsm_bs{config.model.length}'
                f'_{mask_tag}{filter_tag}{wrap_tag}{train_on_pad}'
                f'_{tokenizer_tag}')
    split_names = ['train', 'validation']
    if not all([
            _flm_utils.fsspec_exists(os.path.join(save_dir, split))
            for split in split_names]):
        LOGGER.info('Preparing TinyGSM dataset.')
        ds = datasets.load_dataset(
            'TinyGSM/TinyGSM', split='train',
            cache_dir=config.data.cache_dir)

        EOS = tokenizer.eos_token_id
        BOS = tokenizer.bos_token_id
        PAD = tokenizer.pad_token_id
        sep_ids = tokenizer(
            config.data.separator, add_special_tokens=False).input_ids
        block_size = config.model.length
        train_on_prompt = config.data.train_on_prompt

        def tokenize_qa(example):
            q_ids = tokenizer(
                example['question'].strip(),
                add_special_tokens=False).input_ids
            a_ids = tokenizer(
                example['code'].strip(),
                add_special_tokens=False).input_ids
            ids = [BOS] + q_ids + sep_ids + a_ids + [EOS]
            prompt_len = 1 + len(q_ids) + len(sep_ids)
            return {'input_ids': ids, 'prompt_len': prompt_len}

        tokenized = ds.map(
            tokenize_qa,
            num_proc=config.loader.num_workers,
            remove_columns=ds.column_names,
            desc='Tokenizing TinyGSM')

        if config.data.filter_too_long:
            assert not config.data.wrap
            before = len(tokenized)
            tokenized = tokenized.filter(
                lambda x: len(x['input_ids']) <= block_size,
                num_proc=config.loader.num_workers,
                desc='Filtering too-long examples')
            LOGGER.info(
                f'Filtered TinyGSM: {before} -> {len(tokenized)} '
                f'({before - len(tokenized)} removed)')

        if config.data.wrap:
            tokenized = tokenized.remove_columns('prompt_len')

            def wrap_batch(examples):
                all_ids = list(itertools.chain.from_iterable(
                    examples['input_ids']))
                total = (len(all_ids) // block_size) * block_size
                chunks = [all_ids[i:i + block_size]
                          for i in range(0, total, block_size)]
                masks = [[1] * block_size] * len(chunks)
                return {'input_ids': chunks, 'attention_mask': masks}

            tokenized = tokenized.map(
                wrap_batch,
                batched=True,
                batch_size=1000,
                num_proc=config.loader.num_workers,
                remove_columns=tokenized.column_names,
                desc='Wrapping TinyGSM')
        else:
            def pad_and_mask(example):
                ids = example['input_ids']
                n = len(ids)
                prompt_len = example['prompt_len']
                if n >= block_size:
                    ids = ids[:block_size - 1] + [EOS]
                else:
                    ids = ids + [PAD] * (block_size - n)
                mask_start = 0 if train_on_prompt \
                    else min(prompt_len, block_size)
                if config.data.train_on_pad:
                    mask_end = block_size
                else:
                    mask_end = min(n, block_size)
                mask = ([0] * mask_start
                        + [1] * (mask_end - mask_start)
                        + [0] * (block_size - mask_end))
                return {'input_ids': ids, 'attention_mask': mask}
            tokenized = tokenized.map(
                pad_and_mask,
                num_proc=config.loader.num_workers,
                desc='Padding TinyGSM')

        tmp = tokenized.train_test_split(
            test_size=config.data.val_ratio,
            seed=config.data.val_seed)
        dataset = datasets.DatasetDict({
            'train': tmp['train'],
            'validation': tmp['test']})
        dataset.save_to_disk(save_dir)
    else:
        dataset = datasets.load_from_disk(save_dir)
    return dataset


def get_gsm8k_test_dataset(config, tokenizer):
    """Load and tokenize the local GSM8K test set: input_ids = [BOS] q sep,
    answer = response_ground_truth. Prompts are variable-length sampling prefixes.
    """
    tokenizer_tag = config.data.tokenizer_name_or_path.replace('/', '__')
    save_dir = (f'{config.data.cache_dir}/gsm8k_test'
                f'_{tokenizer_tag}_with_text')

    if _flm_utils.fsspec_exists(save_dir):
        LOGGER.info(f'Loading GSM8K test from cache: {save_dir}')
        return datasets.load_from_disk(save_dir)

    data_path = config.data.data_path
    LOGGER.info(f'Preparing GSM8K test dataset from {data_path}')
    with open(data_path) as f:
        records = json.load(f)

    BOS = tokenizer.bos_token_id
    sep_ids = tokenizer(
        config.data.separator, add_special_tokens=False).input_ids

    def tokenize_example(example):
        q_ids = tokenizer(
            example['prompt'].strip(),
            add_special_tokens=False).input_ids
        a_ids = tokenizer(
            example['response_ground_truth'].strip(),
            add_special_tokens=False).input_ids
        prompt = [BOS] + q_ids + sep_ids
        return {'input_ids': prompt, 'answer': a_ids}

    raw = datasets.Dataset.from_list(records)
    dataset = raw.map(tokenize_example, desc='Tokenizing GSM8K test')
    dataset.save_to_disk(save_dir)
    return dataset


def get_dataset(config, tokenizer, mode='train'):
    """Config-style dataset accessor for tiny_gsm / gsm8k_test."""
    name = config.data.train if mode == 'train' else config.data.valid
    if name == 'tiny_gsm':
        ds = get_tiny_gsm_dataset(config, tokenizer)
        split = 'train' if mode == 'train' else 'validation'
        return ds[split].with_format('torch')
    if name == 'gsm8k_test':
        # ragged answer lists would error under .with_format('torch');
        # caller handles per-example tensoring
        return get_gsm8k_test_dataset(config, tokenizer)
    raise ValueError(
        f"get_dataset only handles tiny_gsm / gsm8k_test, got {name!r}")


def _tiny_gsm_dataloaders(config, tokenizer, skip_train, skip_valid,
                          valid_seed):
    num_gpus = torch.cuda.device_count()
    if num_gpus > 0:
        assert (config.loader.global_batch_size
                == (config.loader.batch_size
                    * config.trainer.num_nodes
                    * num_gpus
                    * config.trainer.accumulate_grad_batches))
    ds = get_tiny_gsm_dataset(config, tokenizer)
    train_set = None if skip_train else ds['train'].with_format('torch')
    valid_set = None if skip_valid else ds['validation'].with_format('torch')

    # forked workers abort with "CUDA error: initialization error" -- cuda is
    # already initialized in the parent by the time the loader forks. spawn
    # starts them clean. persistent_workers keeps spawn's startup off the
    # per-epoch path.
    workers = config.loader.num_workers
    mp_kwargs = ({'multiprocessing_context': 'spawn',
                  'persistent_workers': True} if workers > 0 else {})

    if skip_train:
        train_loader = None
    else:
        train_loader = torch.utils.data.DataLoader(
            train_set,
            batch_size=config.loader.batch_size,
            num_workers=workers,
            pin_memory=config.loader.pin_memory,
            shuffle=True,
            **mp_kwargs)
        train_loader.tokenizer = tokenizer

    if skip_valid:
        valid_loader = None
    else:
        if valid_seed is None:
            shuffle_valid = False
            generator = None
        else:
            shuffle_valid = True
            generator = torch.Generator().manual_seed(valid_seed)
        valid_loader = torch.utils.data.DataLoader(
            valid_set,
            batch_size=config.loader.eval_batch_size,
            num_workers=workers,
            pin_memory=config.loader.pin_memory,
            shuffle=shuffle_valid,
            generator=generator,
            **mp_kwargs)
        valid_loader.tokenizer = tokenizer
    return train_loader, valid_loader


def get_dataloaders(config, tokenizer, skip_train=False,
                    skip_valid=False, valid_seed=None):
    """Drop-in replacement for flm.dataloader.get_dataloaders; routes
    tiny_gsm through the local path, else delegates to flm.dataloader.
    """
    if config.data.train == 'tiny_gsm' or config.data.valid == 'tiny_gsm':
        return _tiny_gsm_dataloaders(
            config, tokenizer, skip_train, skip_valid, valid_seed)
    return _flm.get_dataloaders(
        config, tokenizer,
        skip_train=skip_train, skip_valid=skip_valid,
        valid_seed=valid_seed)
