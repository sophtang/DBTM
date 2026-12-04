# adapted from https://github.com/david3684/flm (apache-2.0)

import torch
import torch.nn.functional as F
import torchmetrics
import transformers


class Perplexity(torchmetrics.aggregation.MeanMetric):
    def update(self, value, weight):
        value, weight = self._cast_and_nan_check_input(
            value, torch.broadcast_to(weight, value.shape))
        if value.numel() == 0:
            return
        self.mean_value += value.sum()
        self.weight += weight.sum()

    def compute(self):
        return torch.exp(self.mean_value / self.weight)


def sample_entropy(tokens):
    out = []
    for s in tokens:
        _, counts = torch.unique(s, return_counts=True, sorted=False)
        out.append(torch.special.entr(counts.float() / counts.sum()).sum().item())
    return out


class GenPPL:
    def __init__(self, model_name='gpt2-large', batch_size=8):
        self.model_name = model_name
        self.batch_size = batch_size
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = None

    @torch.no_grad()
    def update(self, metric, text, max_length, device):
        if self.model is None:
            self.model = transformers.AutoModelForCausalLM.from_pretrained(
                self.model_name).eval()
        self.model.to(device)
        enc = self.tokenizer(text, return_tensors='pt',
                             return_token_type_ids=False,
                             return_attention_mask=True, truncation=True,
                             padding=True, max_length=max_length)
        ids = enc['input_ids'].to(device)
        mask = enc['attention_mask'].to(device)
        bs = min(self.batch_size, ids.shape[0])
        eos = self.tokenizer.eos_token_id
        for i in range(ids.shape[0] // bs):
            for x, m in zip(torch.split(ids[i * bs:(i + 1) * bs], 1024, dim=-1),
                            torch.split(mask[i * bs:(i + 1) * bs], 1024, dim=-1)):
                logits = self.model(x, attention_mask=m)[0].transpose(-1, -2)
                nlls = F.cross_entropy(logits[..., :-1], x[..., 1:],
                                       reduction='none')
                first_eos = (x == eos).cumsum(-1) == 1
                valid = first_eos[..., 1:] + (x != eos)[..., 1:]
                metric.update(nlls * valid, valid)
