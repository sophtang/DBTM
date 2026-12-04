"""hrm-style sparse puzzle embedding.

the identifier table is a buffer, not a parameter, so no optimizer state is
allocated for it (arc-1 is 876k x 512 = 449m entries; a dense adamw group
would cost ~7gb of state and decay every unused row each step). each forward
copies only the rows the batch touches into a small leaf tensor, and those
rows are updated by sign-sgd with decoupled weight decay, coalescing the
gradients of all micro-batches in one optimizer step.

reference: HRM/models/sparse_embedding.py (CastedSparseEmbedding +
CastedSparseEmbeddingSignSGD_Distributed).
"""

import torch
import torch.distributed as dist
import torch.nn as nn


def _all_gather_rows(ids, grads):
    """Gather (ids, grads) from every rank. Ranks may hold different row
    counts, so pad to the max and carry a validity mask. UNTESTED on >1 gpu."""
    ws = dist.get_world_size()
    n = torch.tensor([ids.numel()], device=ids.device, dtype=torch.long)
    counts = [torch.zeros_like(n) for _ in range(ws)]
    dist.all_gather(counts, n)
    m = int(max(int(c.item()) for c in counts))
    d = grads.shape[1]
    pad_ids = torch.zeros(m, dtype=ids.dtype, device=ids.device)
    pad_grads = torch.zeros(m, d, dtype=grads.dtype, device=grads.device)
    pad_ok = torch.zeros(m, dtype=torch.bool, device=ids.device)
    k = ids.numel()
    pad_ids[:k], pad_grads[:k], pad_ok[:k] = ids, grads, True
    out_ids = [torch.zeros_like(pad_ids) for _ in range(ws)]
    out_grads = [torch.zeros_like(pad_grads) for _ in range(ws)]
    out_ok = [torch.zeros_like(pad_ok) for _ in range(ws)]
    dist.all_gather(out_ids, pad_ids)
    dist.all_gather(out_grads, pad_grads)
    dist.all_gather(out_ok, pad_ok)
    ok = torch.cat(out_ok)
    return torch.cat(out_ids)[ok], torch.cat(out_grads)[ok]


class SparsePuzzleEmbedding(nn.Module):
    """Zero-init per-puzzle vectors, updated out-of-band by ``apply_update``
    rather than by the main optimizer."""

    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # buffer, not parameter: keeps the table out of adamw and the ema
        self.register_buffer(
            'weights', torch.zeros(num_embeddings, embedding_dim),
            persistent=True)
        self._local = None
        self._local_ids = None
        self._pending = []

    def forward(self, ids):
        ids = ids.long()
        if not self.training or not torch.is_grad_enabled():
            return self.weights[ids]
        # differentiable copy of the touched rows only; every forward_net call
        # in this micro-batch reuses it, so grads accumulate into one leaf.
        local = self.weights[ids].clone().requires_grad_(True)
        self._local, self._local_ids = local, ids
        return local

    @torch.no_grad()
    def stash_grad(self):
        """Capture this micro-batch's row gradients. Call after backward,
        before the graph's grads are cleared."""
        if self._local is None or self._local.grad is None:
            return
        self._pending.append(
            (self._local_ids.clone(), self._local.grad.clone()))
        self._local = None
        self._local_ids = None

    @torch.no_grad()
    def apply_update(self, lr, weight_decay):
        """Sign-SGD with decoupled weight decay on the touched rows only."""
        if not self._pending:
            return
        ids = torch.cat([i for i, _ in self._pending])
        grads = torch.cat([g for _, g in self._pending]).float()
        self._pending.clear()
        if dist.is_available() and dist.is_initialized() \
                and dist.get_world_size() > 1:
            ids, grads = _all_gather_rows(ids, grads)
        if ids.numel() == 0:
            return
        uniq, inv = ids.unique(return_inverse=True)
        acc = torch.zeros(uniq.shape[0], grads.shape[1],
                          dtype=grads.dtype, device=grads.device)
        acc.scatter_add_(
            0, inv.unsqueeze(-1).expand(-1, grads.shape[1]), grads)
        rows = self.weights[uniq]
        rows.mul_(1.0 - lr * weight_decay).add_(torch.sign(acc), alpha=-lr)
        self.weights[uniq] = rows
