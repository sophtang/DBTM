# adapted from https://github.com/david3684/flm (apache-2.0)

import functools
import itertools
import os
import re

import datasets
import fsspec
import tokenizers
import torch
import transformers

from dbtm import sudoku


def lm1b_detokenizer(x):
    x = x.replace('http : / / ', 'http://')
    x = x.replace('https : / / ', 'https://')
    x = re.sub(r' \'(\w+)', r"'\1", x)
    x = re.sub(r' (\w+) \. ', r' \1. ', x)
    x = re.sub(r' (\w+) \.$', r' \1.', x)
    x = x.replace(' ? ', '? ')
    x = re.sub(r' \?$', '?', x)
    x = x.replace(' ! ', '! ')
    x = re.sub(r' \!$', '!', x)
    x = x.replace(' , ', ', ')
    x = x.replace(' : ', ': ')
    x = x.replace(' ; ', '; ')
    x = x.replace(' / ', '/')
    x = re.sub(r'\" ([^\"]+) \"', r'"\1"', x)
    x = re.sub(r'\' ([^\']+) \'', r"'\1'", x)
    x = re.sub(r'\( ([^\(\)]+) \)', r"(\1)", x)
    x = re.sub(r'\[ ([^\[\]]+) \]', r"[\1]", x)
    x = x.replace('$ ', '$')
    x = x.replace('£ ', '£')
    return x


def _group_texts(examples, block_size, bos, eos):
    concat = list(itertools.chain(*examples['input_ids']))
    n = block_size - 2
    total = (len(concat) // n) * n
    ids = [[bos] + concat[i:i + n] + [eos] for i in range(0, total, n)]
    return {'input_ids': ids,
            'attention_mask': [torch.ones(block_size) for _ in ids]}


def get_tokenizer(config):
    name = config.data.tokenizer_name_or_path
    if name == 'sudoku':
        return sudoku.SudokuTokenizer()
    cls = (transformers.BertTokenizer if name == 'bert-base-uncased'
           else transformers.AutoTokenizer)
    tokenizer = cls.from_pretrained(name)
    if isinstance(tokenizer, (transformers.GPT2TokenizerFast,
                              transformers.GPT2Tokenizer)):
        tokenizer._tokenizer.post_processor = tokenizers.processors.BertProcessing(
            (tokenizer.bos_token, tokenizer.bos_token_id),
            (tokenizer.eos_token, tokenizer.eos_token_id))
    if tokenizer.bos_token is None:
        tokenizer.bos_token = tokenizer.cls_token
    if tokenizer.eos_token is None:
        tokenizer.eos_token = tokenizer.sep_token
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    return tokenizer


def get_dataset(name, tokenizer, mode, cache_dir, block_size, insert_eos=True,
                num_proc=None, revision=None):
    num_proc = num_proc or len(os.sched_getaffinity(0))
    path = os.path.join(cache_dir, f'{name}_{mode}_bs{block_size}_wrapped.dat')
    fs, _ = fsspec.core.url_to_fs(path)
    if fs.exists(path):
        return datasets.load_from_disk(path).with_format('torch')

    if name == 'openwebtext-train':
        data = datasets.load_dataset('openwebtext', split='train[:-100000]',
                                     cache_dir=cache_dir, num_proc=num_proc,
                                     trust_remote_code=True)
    elif name == 'openwebtext-valid':
        data = datasets.load_dataset('openwebtext', split='train[-100000:]',
                                     cache_dir=cache_dir, num_proc=num_proc,
                                     trust_remote_code=True)
    elif name == 'lm1b':
        data = datasets.load_dataset('lm1b', cache_dir=cache_dir,
                                     revision=revision)[mode]
    else:
        raise ValueError(f'unknown dataset {name}')
    detok = lm1b_detokenizer if name == 'lm1b' else None

    EOS = tokenizer.convert_tokens_to_ids(tokenizer.eos_token)
    BOS = tokenizer.convert_tokens_to_ids(tokenizer.bos_token)

    def tokenize(example):
        text = example['text']
        if detok is not None:
            text = [detok(t) for t in text]
        ids = tokenizer(text, add_special_tokens=False,
                        return_attention_mask=False,
                        return_token_type_ids=False)['input_ids']
        if insert_eos:
            ids = [t + [EOS] for t in ids]
        return {'input_ids': ids}

    data = data.map(tokenize, batched=True, num_proc=num_proc,
                    remove_columns=['text'], desc='Tokenizing')
    data = data.map(functools.partial(_group_texts, block_size=block_size,
                                      bos=BOS, eos=EOS),
                    batched=True, num_proc=num_proc, desc='Grouping')
    data.save_to_disk(path)
    return data.with_format('torch')


def get_dataloaders(config, tokenizer, skip_train=False, valid_seed=None):
    d, loader = config.data, config.loader
    if d.train == 'sudoku':
        return sudoku.get_dataloaders(config, tokenizer, skip_train)
    kw = dict(cache_dir=d.cache_dir, block_size=config.model.length,
              num_proc=loader.num_workers or None)
    train = None
    if not skip_train:
        train_set = get_dataset(d.train, tokenizer, 'train',
                                insert_eos=d.insert_train_eos,
                                revision=d.get('revision'), **kw)
        train = torch.utils.data.DataLoader(
            train_set, batch_size=loader.batch_size,
            num_workers=loader.num_workers, pin_memory=loader.pin_memory,
            shuffle=True, persistent_workers=loader.num_workers > 0)
    split = 'test' if d.valid == 'lm1b' else 'validation'
    valid_set = get_dataset(d.valid, tokenizer, split,
                            insert_eos=d.insert_valid_eos,
                            revision=d.get('revision'), **kw)
    generator = (None if valid_seed is None
                 else torch.Generator().manual_seed(valid_seed))
    valid = torch.utils.data.DataLoader(
        valid_set, batch_size=loader.eval_batch_size,
        num_workers=loader.num_workers, pin_memory=loader.pin_memory,
        shuffle=valid_seed is not None, generator=generator)
    return train, valid
