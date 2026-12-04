"""nextlat-style lookahead head for the btm transport map (docs/nextlat.md,
head B adapted to this checkout).

a small residual latent head reads the trunk hidden at a partially-committed
state (stop-grad, so it never shapes the trunk) and predicts where each
uncommitted cell's hidden lands once everything is decided (the clean-state
trunk hidden, stop-grad target, huber). decoded through the DETACHED map
output_layer it yields a per-cell distribution over the finished solution;
its probability of the token the map would commit now is a commit score
(sampling.refinement_conf=lookahead_agree), an alternative ordering to the
softmax peak and the phi head.

v1 simplification vs the doc: no revealed-token input U and no flag channel.
the trunk hidden already encodes which cells are committed (a committed cell
holds its clean one-hot at the input), so the flag is redundant and dropping
it keeps _refinement_conf's signature unchanged at every call site.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# reusable components from flm's dit
import models.dit as flm_dit

Rotary = flm_dit.Rotary
TimestepEmbedder = flm_dit.TimestepEmbedder
DDiTBlock = flm_dit.DDiTBlock


class LatentHead(nn.Module):
    """residual latent-prediction head over the trunk hidden state.

    (B, L, D_in) -> (B, L, D_in): h + out_proj(blocks(proj(h))). out_proj is
    zero-init and the ddit blocks are identity at init (adaLN zero-init), so
    the head is exactly the identity at step 0 and the initial loss is the
    huber distance between the source and clean hiddens, a readable baseline.
    """

    def __init__(self, config, dim_in: int):
        super().__init__()
        ac = config.algo

        dim = int(getattr(ac, 'lookahead_head_dim', 256))
        n_heads = int(getattr(ac, 'lookahead_n_heads', 4))
        n_blocks = int(getattr(ac, 'lookahead_blocks', 2))
        cond_dim = int(config.model.cond_dim)
        dropout = float(getattr(config.model, 'dropout', 0.0))

        self.proj = nn.Linear(dim_in, dim)
        self.sigma_map = TimestepEmbedder(cond_dim)
        self.rotary_emb = Rotary(dim // n_heads)
        self.blocks = nn.ModuleList([
            DDiTBlock(dim=dim, n_heads=n_heads, cond_dim=cond_dim,
                      adaLN=True, dropout=dropout)
            for _ in range(n_blocks)
        ])
        self.out_proj = nn.Linear(dim, dim_in)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        # constant time token, matching the autonomous trunk
        t = torch.full((x.shape[0],), 0.5, device=x.device, dtype=torch.float32)
        t_cond = F.silu(self.sigma_map(t))
        rotary_cos_sin = self.rotary_emb(h)
        with torch.amp.autocast(device_type=h.device.type,
                                dtype=torch.bfloat16):
            for block in self.blocks:
                h = block(h, rotary_cos_sin, c=t_cond)
            h = self.out_proj(h)
        return x + h.to(x.dtype)


class NextLatMixin:
    """lookahead-head wiring for REFINE_ATM. inert with lookahead_lambda=0:
    no module, no parameter, no forward, byte-identical training path."""

    def _nextlat_init(self, config):
        ac = config.algo
        self.lookahead_lambda = float(getattr(ac, 'lookahead_lambda', 0.0))
        if self.lookahead_lambda > 0:
            assert self.pertoken_alpha, (
                'lookahead_lambda needs pertoken_alpha=true: the loss builds '
                'clean-context states')

    def _get_parameters(self):
        # the lookahead head is ema'd with phi (predictor_ema over
        # _predictor_parameters), NOT with the map: the shared map ema zips
        # shadows positionally, so warm-starting a head-on model from a
        # pre-head checkpoint would silently truncate every ema op.
        params = super()._get_parameters()
        lah = getattr(self.backbone, 'lookahead_head', None)
        if lah is None:
            return params
        exclude = {id(p) for p in lah.parameters()}
        return [p for p in params if id(p) not in exclude]

    def _decode_hidden_detached(self, hidden):
        """(B, L, D) hidden -> (B, L, V) logits through the map's output_layer
        with detached weights, so nothing trained through the decode can move
        the map."""
        bb = self.backbone
        t = torch.full((hidden.shape[0],), 0.5, device=hidden.device,
                       dtype=torch.float32)
        t_cond = F.silu(bb.sigma_map(t)).detach()
        params = {k: v.detach()
                  for k, v in bb.output_layer.state_dict(keep_vars=True).items()}
        with torch.amp.autocast(device_type=hidden.device.type,
                                dtype=torch.bfloat16):
            return torch.func.functional_call(
                bb.output_layer, params, (hidden,), {'c': t_cond})

    def _lookahead_loss(self, x0, valid, prompt_len=None):
        """huber between the head's prediction from a clean-context state and
        the clean-state trunk hidden, on uncommitted answer cells. both
        forwards are no-grad: the head trains, the trunk is untouched."""
        B, L = x0.shape[0], self.num_tokens
        X1 = F.one_hot(x0, self.vocab_size).float()
        z = self.noise_scale * torch.randn_like(X1)
        if self.ot_coupling:
            z = self._couple_noise(z, x0)
        a = self.schedule_exponent if self.self_stopping else 1.0
        t = self._sample_t_clean_context(B, L, prompt_len)   # (B, L)
        alpha, _ = self._interp_coeffs(t.view(B, L, 1), a)
        I_X = (1.0 - alpha) * X1 + alpha * z
        noisy = t < self.t_max
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        if prefix_mask is not None:
            I_X = torch.where(prefix_mask.unsqueeze(-1), X1, I_X)
        zeros = torch.zeros(B, device=self.device)

        with torch.no_grad():
            out_src, hidden_src = self.forward_net(
                I_X, zeros, return_hidden=True)
            _, hidden_clean = self.forward_net(X1, zeros, return_hidden=True)

        H_hat = self.backbone.lookahead_head(hidden_src.detach())
        per = F.smooth_l1_loss(H_hat.float(), hidden_clean.detach().float(),
                               reduction='none').mean(-1)
        mask = valid.bool() & noisy
        if prefix_mask is not None:
            mask = mask & (~prefix_mask)
        maskf = mask.float()
        loss = (per * maskf).sum() / maskf.sum().clamp(min=1)

        with torch.no_grad():
            la_pred = self._decode_hidden_detached(H_hat).argmax(dim=-1)
            acc = ((la_pred == x0).float() * maskf).sum() \
                / maskf.sum().clamp(min=1)
            base = ((out_src.argmax(dim=-1) == x0).float() * maskf).sum() \
                / maskf.sum().clamp(min=1)
        self.log('train/lookahead_acc', acc, sync_dist=True)
        self.log('train/lookahead_base_acc', base, sync_dist=True)
        return loss

    def _lookahead_conf(self, probs, hidden):
        """commit score: the decoded lookahead's probability of the token the
        map would commit now. lives in [0, 1] like the softmax peak, so
        refinement_threshold and the floor work unchanged."""
        assert hidden is not None, (
            'refinement_conf=lookahead_agree needs the trunk hidden; '
            '_conf_needs_hidden should have requested it')
        H_hat = self.backbone.lookahead_head(hidden)
        q = self._decode_hidden_detached(H_hat).softmax(dim=-1)
        return q.gather(-1, probs.argmax(dim=-1, keepdim=True)).squeeze(-1)
