import gc
import json

import hydra
import lightning as L
import torch

from dbtm import data, sudoku
from dbtm.algo import DBTM
from dbtm.metrics import GenPPL, Perplexity, sample_entropy


def load_model(config, tokenizer):
    model = DBTM(config, tokenizer)
    ckpt = torch.load(config.eval.checkpoint_path, map_location='cpu',
                      weights_only=False)
    model.load_state_dict(ckpt['state_dict'])
    model.on_load_checkpoint(ckpt)
    model.to('cuda' if torch.cuda.is_available() else 'cpu').eval()
    model.load_ema()
    return model


@torch.no_grad()
def sample(model, num_rounds, n, batch_size):
    out, got = [], 0
    while got < n:
        b = min(batch_size, n - got)
        model.eval_mode()
        try:
            out.append(model.generate(b, num_rounds).cpu())
        finally:
            model.train_mode()
        gc.collect()
        got += b
    return torch.cat(out)


@torch.no_grad()
def eval_sudoku(config, model, tokenizer):
    ds = sudoku.get_dataset(config, tokenizer)['validation']
    P, bs = tokenizer.prompt_len, int(config.eval.batch_size)
    results = []
    for r in config.eval.rounds:
        L.seed_everything(config.seed)
        correct = []
        for s in range(0, len(ds), bs):
            x0 = ds[s:s + bs]['input_ids'].to(model.device)
            model.eval_mode()
            try:
                gen = model.generate(x0.shape[0], int(r), prefix=x0[:, :P])
            finally:
                model.train_mode()
            correct += (gen[:, P:] == x0[:, P:]).all(dim=1).tolist()
        n = sum(correct)
        print(f'NFE {int(r):>5}  solved {n}/{len(correct)} '
              f'({100 * n / len(correct):.2f}%)', flush=True)
        results.append({'nfe': int(r), 'solved': n, 'total': len(correct),
                        'correct': correct})
    return results


@hydra.main(version_base=None, config_path='../configs', config_name='config')
def main(config):
    tokenizer = data.get_tokenizer(config)
    model = load_model(config, tokenizer)
    if config.data.train == 'sudoku':
        results = eval_sudoku(config, model, tokenizer)
        if config.eval.output_path:
            with open(config.eval.output_path, 'w') as f:
                json.dump(results, f, indent=2)
        return
    scorer = GenPPL(config.eval.gen_ppl_model, config.eval.perplexity_batch_size)
    results = []
    for r in config.eval.rounds:
        L.seed_everything(config.seed)
        samples = sample(model, int(r), int(config.eval.num_samples),
                         int(config.eval.batch_size))
        text = tokenizer.batch_decode(samples)
        ppl = Perplexity().to(model.device)
        scorer.update(ppl, text, model.num_tokens, model.device)
        ent = sample_entropy(samples)
        row = {'nfe': int(r), 'gen_ppl': ppl.compute().item(),
               'entropy': sum(ent) / len(ent)}
        print(f"NFE {row['nfe']:>5}  gen_ppl {row['gen_ppl']:9.2f}  "
              f"entropy {row['entropy']:.3f}", flush=True)
        results.append({**row, 'samples': text})
    if config.eval.output_path:
        with open(config.eval.output_path, 'w') as f:
            json.dump(results, f, indent=2)


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    main()
