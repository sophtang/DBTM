"""per-vocab-id token-type weights for the gsm8k code loss (phase 1).

decodes each vocab id and up-weights execution-critical code tokens (operators,
punctuation, numbers, python keywords, whitespace, triple-quote), neutral
otherwise. also returns the triple-quote indicator used to find the docstring
span (down-weighted separately since it is contiguous in the sequence).
"""
import keyword

import torch

# python keywords + the few builtins/annotations tinygsm bodies rely on.
_CODE_WORDS = set(keyword.kwlist) | {'math', 'int', 'float', 'return', 'def'}


def build_token_type_weights(tokenizer, vocab_size, code_weight):
    """Return (base_w, quote_ind), both length-``vocab_size`` tensors.

    base_w[i] = code_weight for code-structural ids, 1.0 otherwise.
    quote_ind[i] = True if decoding id i yields a ``'''`` / ``\"\"\"`` token.
    """
    base = torch.ones(vocab_size, dtype=torch.float32)
    quote = torch.zeros(vocab_size, dtype=torch.bool)
    n = min(len(tokenizer), vocab_size)
    for i in range(n):
        s = tokenizer.decode([i])
        core = s.strip()
        if "'''" in s or '"""' in s:
            quote[i] = True
            base[i] = code_weight
        elif s.strip('\n\r\t ') == '':          # whitespace / newline / indent
            base[i] = code_weight
        elif core.isdigit():                     # numeric literal (per-char)
            base[i] = code_weight
        elif core in _CODE_WORDS:                # keyword
            base[i] = code_weight
        elif core and not any(ch.isalnum() for ch in core):  # operator / punct
            base[i] = code_weight
        # else: word / identifier / NL / pad -> 1.0
    return base, quote
