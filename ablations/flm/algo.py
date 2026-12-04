import os
import collections

import numpy as np
import torch
import torch.nn.functional as F
import wandb
import trainer_base
import utils
import math
import models
from torch.func import functional_call
from models.dit import modulate_fused
import functools
from entmax import entmax_bisect

def stopgrad(x):
    """Stop gradient for x."""
    return x.detach()


# ════════════════════════════════════════════════════════════════
#  FLM (Flow Language Model) family
# ════════════════════════════════════════════════════════════════


class FLMBase(trainer_base.TrainerBase):
    """Base class for FLM/FMLM.
    """

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self.t_min = config.algo.t_min
        self.t_max = config.algo.t_max
        self.lut_a2g, self.lut_g2a = utils.build_luts(K=self.vocab_size)
        self._is_resuming = (
            config.checkpointing.resume_from_ckpt
            and config.checkpointing.resume_ckpt_path is not None
            and utils.fsspec_exists(config.checkpointing.resume_ckpt_path)
        )

    def _validate_configuration(self):
        pass

    def training_step(self, batch, batch_idx):
        return super().training_step(batch, batch_idx)

    def _process_sigma(self, sigma):
        if sigma.ndim == 1:
            sigma = sigma.unsqueeze(-1)
        assert sigma.ndim == 2
        sigma = sigma.mean(-1).squeeze()
        if sigma.ndim == 0:
            sigma = sigma.unsqueeze(0)
        if not self.config.algo.time_conditioning:
            sigma = torch.zeros_like(sigma)
        assert sigma.ndim == 1, sigma.shape
        return sigma

    def _process_model_output(self, model_output, xt, sigma, cap_value = 30.0):
        del xt, sigma
        model_output = cap_value * torch.tanh(model_output / cap_value)
        return model_output.log_softmax(dim=-1)

    def _process_model_input(self, x0, valid_tokens):
        return x0, None, valid_tokens

    def _loss(self, x0, valid_tokens,
              current_accumulation_step=None,
              train_mode=False,
              xT=None, given_t=None, not_sampling_t=False):
        """Override to always dispatch to self.loss() for all FLM classes."""
        (input_tokens, output_tokens,
         valid_tokens) = self._process_model_input(x0, valid_tokens)
        loss = self.loss(input_tokens, output_tokens,
                         current_accumulation_step, train_mode,
                         xT=xT, given_t=given_t,
                         not_sampling_t=not_sampling_t)
        assert loss.ndim == 2
        if self.ignore_bos:
            loss[:, 1:] = loss[:, 1:]
            valid_tokens[:, 1:] = valid_tokens[:, 1:]

        nlls = (loss * valid_tokens).sum()
        num_tokens = valid_tokens.sum()
        token_nll = nlls / num_tokens
        return trainer_base.Loss(loss=token_nll,
                                 nlls=nlls,
                                 prior_loss=0.0,
                                 num_tokens=num_tokens)

    def loss(self, x0, output_tokens,
             current_accumulation_step=None, train_mode=False,
             xT=None, given_t=None, not_sampling_t=False):
        raise NotImplementedError

    def nll(self, input_tokens, output_tokens,
            current_accumulation_step=None, train_mode=False):
        raise NotImplementedError

    def _sample_t_interval(self, n, accum_step, t_min=None, t_max=None):
        if t_min is None:
            t_min = self.t_min
        if t_max is None:
            t_max = self.t_max
        if accum_step is not None:
            batch_dim = n
            n = self.config.loader.global_batch_size
        _eps_t = torch.rand(n, device=self.device)
        if self.antithetic_sampling:
            offset = torch.arange(n, device=self.device) / n
            _eps_t = (_eps_t / n + offset) % 1
            perm = torch.randperm(n, device=self.device)
            _eps_t = _eps_t[perm]
        t = (t_max - t_min) * _eps_t + t_min
        if accum_step is not None:
            t = t.chunk(self.trainer.num_nodes)[self.trainer.node_rank]
            t = t.chunk(self.trainer.num_devices)[self.trainer.local_rank]
            t = t.chunk(self.trainer.accumulate_grad_batches)[accum_step]
            t = t[:batch_dim]
        return t

    def _tau_to_t(self, tau):
        """Convert discrete time tau to continuous time t."""
        return utils.alpha_to_gamma(tau, self.lut_a2g)

    def _t_to_tau(self, t):
        """Convert continuous time t to discrete time tau."""
        return utils.gamma_to_alpha(t, self.lut_g2a)

    def corrupt_continuous(self, x0, t):
        """Corrupt data x0 at time t using linear interpolation with Gaussian noise."""
        t = t.unsqueeze(-1).unsqueeze(-1)
        target_data = F.one_hot(x0, self.vocab_size).float()
        noise = torch.randn_like(target_data, dtype=torch.float32)
        x_t = (1 - t) * noise + t * target_data
        return x_t, target_data

    def load_state_dict(self, state_dict, strict=True):
        return super().load_state_dict(state_dict, strict=False)

    def on_load_checkpoint(self, checkpoint):
        print("Resuming training from checkpoint...")
        self._is_resuming = True
        if 'state_dict' in checkpoint:
            checkpoint['state_dict'] = self._filter_checkpoint_state_dict(
                checkpoint['state_dict'])
        if self.config.mode == 'sample_eval':
            if getattr(self.backbone, 'learnable_loss_weighting', None) is not None:
                if not any(k.startswith('backbone.learnable_loss_weighting')
                           for k in checkpoint['state_dict'].keys()):
                    print("Learnable_loss_weighting not found in checkpoint. "
                          "Initializing from scratch for eval mode.")
                    for name, param in self.backbone.learnable_loss_weighting.named_parameters():
                        param_key = f'backbone.learnable_loss_weighting.{name}'
                        checkpoint['state_dict'][param_key] = param.data.clone()
        super().on_load_checkpoint(checkpoint)

    def on_save_checkpoint(self, checkpoint):
        checkpoint['state_dict'] = collections.OrderedDict(
            (k, v) for k, v in checkpoint['state_dict'].items()
            if not k.startswith('teacher'))
        super().on_save_checkpoint(checkpoint)

    def _filter_checkpoint_state_dict(self, state_dict):
        """Filter teacher keys and strip _orig_mod from checkpoint state_dict."""
        new_state_dict = collections.OrderedDict()
        for k, v in state_dict.items():
            if k.startswith('teacher'):
                continue
            new_key = k.replace('._orig_mod.', '.')
            new_state_dict[new_key] = v
        return new_state_dict

    def forward_no_softmax(self, xt, tau, tau_prime=None, **kwargs):
        tau = self._process_sigma(tau)
        if tau_prime is not None:
            tau_prime = self._process_sigma(tau_prime)
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.float32):
            model_output = self.backbone(xt, tau, tau_prime, **kwargs)
        return model_output

    def _extract_ema_state_dict(self, model, checkpoint):
        """Extract EMA parameters from checkpoint into a state_dict for model."""
        ema_state = checkpoint.get('ema', None)
        if not ema_state:
            print("Warning: No EMA found, using regular state_dict")
            return {k.replace('backbone.', '').replace('._orig_mod.', ''): v
                    for k, v in checkpoint['state_dict'].items()
                    if k.startswith('backbone.')}

        new_sd = collections.OrderedDict()
        shadow_params = ema_state['shadow_params']
        param_names = [n for n, p in model.named_parameters()
                       if p.requires_grad]
        print(f"EMA shadow_params: {len(shadow_params)}, "
              f"Model param_names: {len(param_names)}")
        min_len = min(len(shadow_params), len(param_names))
        for name, val in zip(param_names[:min_len],
                             shadow_params[:min_len]):
            new_sd[name] = val
        for k, v in checkpoint['state_dict'].items():
            clean_k = k.replace('backbone.', '').replace('._orig_mod.', '')
            if (clean_k not in new_sd
                    and clean_k in [n for n, _ in model.named_parameters()]):
                new_sd[clean_k] = v
                print(f"Loaded missing param from state_dict: {clean_k}")
        if len(shadow_params) != len(param_names):
            print(f"Warning: EMA param count mismatch. "
                  f"Loaded {min_len}/{len(param_names)} from EMA, "
                  f"rest from state_dict")
        return new_sd

    def _load_teacher_model(self, path, use_plain_config=True):
        """Load a frozen teacher model from checkpoint.

        Args:
            path: Path to checkpoint file.
            use_plain_config: If True, temporarily disable double_temb and
                learnable_loss_weighting when building the teacher
                (to match EMA parameter shapes from a base model).
        """
        print(f"Loading teacher model from: {path}")
        if use_plain_config:
            saved = (self.config.algo.double_temb,
                     self.config.algo.learnable_loss_weighting)
            self.config.algo.double_temb = False
            self.config.algo.learnable_loss_weighting = False

        assert self.config.algo.backbone == 'dit', \
            "Only DIT backbone supported for teacher model"
        model = models.dit.DIT(self.config, vocab_size=self.vocab_size)

        if use_plain_config:
            (self.config.algo.double_temb,
             self.config.algo.learnable_loss_weighting) = saved

        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        state_dict = self._extract_ema_state_dict(model, checkpoint)
        model.load_state_dict(state_dict, strict=False)
        model = model.to(self.device).eval()
        for param in model.parameters():
            param.requires_grad = False
        return model

    def _copy_teacher_weights_to_student(self, teacher_dict):
        """Copy teacher weights to student backbone and zero-init sigma_map_prime."""
        with torch.no_grad():
            student_dict = self.backbone.state_dict()
            for name, param in teacher_dict.items():
                print(f"Copying parameter: {name}")
                if name in student_dict:
                    student_dict[name].copy_(param)
            if (hasattr(self.backbone, 'sigma_map_prime')
                    and self.backbone.sigma_map_prime is not None):
                for name, param in self.backbone.sigma_map_prime.named_parameters():
                    if 'mlp.2' in name:
                        param.zero_()
                        print(f"Zero initialized student sigma_map_prime: {name}")

    @staticmethod
    def _zero_init_module(module):
        for m in module.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.data.zero_()
                if m.bias is not None:
                    m.bias.data.zero_()

    @staticmethod
    def _random_init_module(module, std=0.02):
        for m in module.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.data.normal_(mean=0.0, std=std)
                if m.bias is not None:
                    m.bias.data.zero_()


class FLM(FLMBase):
    def loss(self, x0, output_tokens,
             current_accumulation_step=None, train_mode=False,
             xT=None, given_t=None, not_sampling_t=False):
        del given_t, not_sampling_t, output_tokens
        B = x0.shape[0]
        tau_t = self._sample_t_interval(B, current_accumulation_step,
                                    t_min=self.t_min, t_max=self.t_max)
        t = self._tau_to_t(tau_t)
        x_t, target_data = self.corrupt_continuous(x0, t)
        f = self.forward(x_t, tau_t) #condition on tau_t
        tfm_loss = -(target_data * f).sum(dim=-1)

        if self.config.algo.learnable_loss_weighting is True:
            loss_weight = self.backbone.learnable_loss_weighting(tau_t)
            loss_weight = loss_weight.unsqueeze(-1)
            tfm_loss = torch.exp(-loss_weight) * tfm_loss + loss_weight
        return tfm_loss

    @torch.no_grad()
    def generate_samples(self, num_samples, num_steps=None, eps=1e-5):
        """Generate samples using Euler ODE solver."""
        if num_steps is None:
            num_steps = self.config.sampling.steps
        B = num_samples
        V = self.vocab_size
        L = self.num_tokens
        device = self.device

        tau_vals = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
        z = torch.randn((num_samples, L, V), device=device, dtype=self.dtype)

        for i in range(num_steps):
            tau_t_curr = tau_vals[i]
            tau_t_next = tau_vals[i + 1]
            tau_t_in = tau_t_curr.expand(B)
            t_in = self._tau_to_t(tau_t_in)
            dt = self._tau_to_t(tau_t_next.expand(B)) - t_in
            x_1_pred = self.forward(z, tau_t_in)
            x_1_pred_probs = x_1_pred.exp()

            if i == num_steps - 1:
                z = x_1_pred_probs
                break

            v = (x_1_pred_probs - z) / (1.0 - t_in.view(-1, 1, 1) + 1e-5)
            z = z + dt.view(-1, 1, 1) * v

        return z.argmax(dim=-1)
    
class FMLM(FLMBase):

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self._validate_configuration()
        self.teacher_model = None


    def setup(self, stage: str):
        if self.teacher_model is None:
            self._initialize_teacher()
        if stage == 'fit' and not self._is_resuming:
            print(">>> Initializing student from teacher...")
            self._initialize_student_from_teacher()
        elif self._is_resuming:
            print(">>> Skipping student initialization (resuming from checkpoint).")

    def _initialize_teacher(self):
        path = self.config.algo.teacher_path
        if path is None or path == "":
            print("No teacher model specified, skipping teacher initialization")
            return
        self.teacher_model = self._load_teacher_model(path, use_plain_config=True)

    def _initialize_student_from_teacher(self):
        if self.teacher_model is None or not self.config.algo.initialize_student_from_teacher:
            return
        self._copy_teacher_weights_to_student(self.teacher_model.state_dict())

    def _validate_configuration(self):
        assert self.config.algo.double_temb == True, \
            "FMLM denoiser requires double time-emb conditioning to be True"

        assert type(self.config.algo.diagonal_fraction) == float, \
            "diagonal_fraction must be a float"
        assert 0 <= self.config.algo.diagonal_fraction <= 1, \
            "diagonal_fraction must be between 0 and 1"

        assert self.config.algo.distillation_method in ["PSD", "LSD", "ESD"], \
            "FMLM denoiser must distill using PSD, LSD, or ESD"
        if self.config.algo.distillation_method == "LSD":
            assert 2 >= self.config.algo.entmax_temp_lsd >= 1, \
                "entmax_temp_lsd must be in [1,2] for LSD distillation"
            assert not self.config.algo.backprop_entmax_temp_lsd, \
                "backprop_entmax_temp_lsd is not coded for LSD distillation"

    def forward(self, xt, sigma, sigma_prime=None, use_jvp_attn=False, **kwargs):
        return super().forward(xt, sigma, sigma_prime, use_jvp_attn=use_jvp_attn, **kwargs)

    def forward_with_ema(self, *args, **kwargs):
        ema_to_use = self.ema
        assert ema_to_use is not None, "EMA must be available"
        ema_to_use.store(self._get_parameters())
        ema_to_use.copy_to(self._get_parameters())
        try:
            with torch.no_grad():
                self.backbone.eval()
                out = self.forward(*args, **kwargs)
            return out
        finally:
            ema_to_use.restore(self._get_parameters())
            self.backbone.train()

    def teacher_forward(self, xt, tau=None, d=None, use_jvp_attn=False):
        del d, use_jvp_attn
        sigma = tau.unsqueeze(-1) if tau.ndim == 1 else tau
        sigma = self._process_sigma(sigma)
        with torch.no_grad():
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.float32):
                model_output = self.teacher_model(xt, sigma)
        return self._process_model_output(model_output=model_output, xt=xt, sigma=sigma)

    def _d_tau_by_d_t(self, t):
        return utils.d_alpha_by_d_gamma(t, self.lut_g2a)

    def _sample_multi_t_interval(self, n, accum_step, num_per_sample, t_min=None, t_max=None):
        """Sample num_per_sample times from [t_min, t_max], returned sorted."""
        if t_min is None:
            t_min = self.t_min
        if t_max is None:
            t_max = self.t_max

        if accum_step is not None:
            batch_dim = n
            total_n = self.config.loader.global_batch_size * num_per_sample
        else:
            batch_dim = n
            total_n = n * num_per_sample

        _eps_t = torch.rand(total_n, device=self.device)
        if self.antithetic_sampling:
            offset = torch.arange(total_n, device=self.device) / total_n
            _eps_t = (_eps_t / total_n + offset) % 1
            perm = torch.randperm(total_n, device=self.device)
            _eps_t = _eps_t[perm]

        t_all = (t_max - t_min) * _eps_t + t_min

        if accum_step is not None:
            t_all = t_all.view(-1, num_per_sample)
            t_all = t_all.chunk(self.trainer.num_nodes)[self.trainer.node_rank]
            t_all = t_all.chunk(self.trainer.num_devices)[self.trainer.local_rank]
            t_all = t_all.chunk(self.trainer.accumulate_grad_batches)[accum_step]
            t_all = t_all[:batch_dim]
        else:
            t_all = t_all.view(batch_dim, num_per_sample)

        t_sorted, _ = torch.sort(t_all, dim=-1)
        return [t_sorted[:, i] for i in range(num_per_sample)]

    def _get_split_indices(self, n, accum_step, ratios):
        """Split batch indices into category sets"""
        assert sum(ratios) < 0.999, "Sum of ratios must be less than 1.0, leave one ratio out"

        batch_dim = n
        if accum_step is not None:
            n_total = self.config.loader.global_batch_size
            num_nodes = self.trainer.num_nodes
            num_devices = self.trainer.num_devices
            accum_batches = self.trainer.accumulate_grad_batches
            node_rank = self.trainer.node_rank
            local_rank = self.trainer.local_rank
            current_accum = accum_step
        else:
            n_total = n
            num_nodes = num_devices = accum_batches = 1
            node_rank = local_rank = current_accum = 0

        total_chunks = num_nodes * num_devices * accum_batches
        chunk_idx = (node_rank * num_devices * accum_batches
                     + local_rank * accum_batches
                     + current_accum)

        num_categories = len(ratios) + 1
        global_counts = [0] * num_categories
        net_ratio, prev_num = 0, 0
        for i, ratio in enumerate(ratios):
            net_ratio += ratio
            num_a = int(n_total * net_ratio)
            global_counts[i] = num_a - prev_num
            prev_num = num_a
        global_counts[-1] = n_total - prev_num

        local_counts = []
        for cnt in global_counts:
            base, rem = divmod(cnt, total_chunks)
            local_counts.append(base + (1 if chunk_idx < rem else 0))

        local_size = sum(local_counts)
        local_assignments = torch.empty(local_size, device=self.device, dtype=torch.long)
        offset = 0
        for i, cnt in enumerate(local_counts):
            local_assignments[offset:offset + cnt] = i
            offset += cnt

        seed = self.global_step * total_chunks + chunk_idx
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        perm = torch.randperm(local_size, device=self.device, generator=g)
        local_assignments = local_assignments[perm][:batch_dim]

        return [(local_assignments == i).nonzero(as_tuple=True)[0]
                for i in range(num_categories)]

    def loss(self, x1, output_tokens,
             current_accumulation_step=None, train_mode=False, xT=None,
             given_t=None, not_sampling_t=False):
        del given_t, not_sampling_t
        del output_tokens, train_mode, xT
        B, L = x1.shape[0], x1.shape[1]

        tau_diag = self._sample_t_interval(B, current_accumulation_step,
                                           t_min=self.t_min, t_max=self.t_max)
        set_midpoint = getattr(self.config.algo, 'set_midpoint', 'midpoint')
        if self.config.algo.offdiagonal_sampling == "uniform_st":
            tau_s_offdiag, tau_t_offdiag = self._sample_multi_t_interval(
                B, current_accumulation_step, 2,
                t_min=self.t_min, t_max=self.t_max)
        else:  # uniform_diff
            tau_d_offdiag = self._sample_t_interval(
                B, current_accumulation_step, t_min=self.t_min, t_max=self.t_max)
            tau_s_offdiag = self._sample_t_interval(
                B, current_accumulation_step, t_min=self.t_min, t_max=self.t_max)
            tau_s_offdiag = tau_s_offdiag * (1 - tau_d_offdiag)
            tau_t_offdiag = tau_s_offdiag + tau_d_offdiag

        idx_diag, idx_offdiag_bndry, idx_offdiag = self._get_split_indices(
            B, current_accumulation_step,
            ratios=(self.config.algo.diagonal_fraction,
                    (1.0 - self.config.algo.diagonal_fraction)
                    * (1.0 / self.config.algo.boundary_prob)))
        tau_s = torch.zeros(B, device=self.device)
        tau_t = torch.zeros(B, device=self.device)
        tau_s[idx_diag] = tau_diag[idx_diag]
        tau_s[idx_offdiag_bndry] = 0.0
        tau_s[idx_offdiag] = tau_s_offdiag[idx_offdiag]
        tau_t[idx_diag] = tau_diag[idx_diag]
        tau_t[idx_offdiag_bndry] = 1.0
        tau_t[idx_offdiag] = tau_t_offdiag[idx_offdiag]

        tau_s = torch.clamp(tau_s, 0.0, 1.0)
        tau_t = torch.clamp(tau_t, 0.0, 1.0)

        idx_offdiag = torch.cat([idx_offdiag, idx_offdiag_bndry])
        has_diag = idx_diag.numel() > 0
        has_offdiag = idx_offdiag.numel() > 0

        if set_midpoint == 'midpoint':
            tau_u = 0.5 * (tau_s + tau_t)
        else:  # random
            tau_u = tau_s + torch.rand_like(tau_s) * (tau_t - tau_s)
        s = self._tau_to_t(tau_s)
        u = self._tau_to_t(tau_u)
        t = self._tau_to_t(tau_t)

        x_s, target_data = self.corrupt_continuous(x1, s)

        if self.teacher_model is None or not has_diag:
            on_diagonal_target = target_data[idx_diag]
        else:
            on_diagonal_target = self.teacher_forward(x_s[idx_diag], tau_s[idx_diag]).exp()
        on_diagonal_target = stopgrad(on_diagonal_target)

        if self.config.algo.distillation_method == "PSD":
            log_D_st = self.forward(x_s, tau_s, tau_t)
            _fwd = (self.forward_with_ema
                    if getattr(self.config.algo, 'use_ema_for_psd_target', False)
                    else self.forward)
            if has_offdiag:
                with torch.no_grad():
                    x_s_od = x_s[idx_offdiag]
                    s_od = s[idx_offdiag].view(-1, 1, 1)
                    u_od = u[idx_offdiag].view(-1, 1, 1)
                    t_od = t[idx_offdiag].view(-1, 1, 1)
                    tau_s_od = tau_s[idx_offdiag]
                    tau_u_od = tau_u[idx_offdiag]
                    tau_t_od = tau_t[idx_offdiag]
                    D_su_offdiag = _fwd(x_s_od, tau_s_od, tau_u_od).exp()
                    X_su = ((1 - u_od) / (1 - s_od + 1e-8)) * x_s_od \
                           + ((u_od - s_od) / (1 - s_od + 1e-8)) * D_su_offdiag
                    D_ut_offdiag = _fwd(X_su, tau_u_od, tau_t_od).exp()
                    lambda_sut = ((1 - t_od) * (u_od - s_od)
                                  / ((1 - u_od) * (t_od - s_od) + 1e-8))
                    offdiag_target = stopgrad(
                        lambda_sut * D_su_offdiag + (1 - lambda_sut) * D_ut_offdiag)

                if not self.config.algo.use_mse_loss_psd:
                    offdiag_loss = -(offdiag_target * log_D_st[idx_offdiag]).sum(dim=-1)
                else:
                    offdiag_loss = F.mse_loss(
                        log_D_st[idx_offdiag].exp(), offdiag_target,
                        reduction='none').sum(dim=-1)
            else:
                offdiag_loss = x_s.new_empty((0, L))

            if has_diag:
                if not self.config.algo.use_mse_loss_psd:
                    diag_loss = -(on_diagonal_target * log_D_st[idx_diag]).sum(dim=-1)
                else:
                    diag_loss = F.mse_loss(
                        log_D_st[idx_diag].exp(), on_diagonal_target,
                        reduction='none').sum(dim=-1)
            else:
                diag_loss = x_s.new_empty((0, L))

            if self.config.algo.rescale_offdiag_loss_psd is True and has_offdiag:
                offdiag_loss = offdiag_loss * (
                    (t_od - s_od) / (1 - s_od + 1e-8)).view(-1, 1).pow(2)

        elif self.config.algo.distillation_method == "ESD":
            raise NotImplementedError
        else: #LSD
            use_jvp_attn = True

            if has_diag:
                log_D_st_diag = self.forward(
                    x_s[idx_diag], tau_s[idx_diag], tau_t[idx_diag], use_jvp_attn=False)
                diag_loss = -(on_diagonal_target * log_D_st_diag).sum(dim=-1)
            else:
                log_D_st_diag = x_s.new_empty((0, L, self.vocab_size))
                diag_loss = x_s.new_empty((0, L))

            if has_offdiag:
                with torch.no_grad():
                    x_s_od = x_s[idx_offdiag]
                    s_od = s[idx_offdiag].view(-1, 1, 1)
                    t_od = t[idx_offdiag].view(-1, 1, 1)
                    tau_s_od = tau_s[idx_offdiag]
                    tau_t_od = tau_t[idx_offdiag]

                with torch.enable_grad():
                    def forward_t(tau_t_val):
                        return self.forward(
                            x_s_od, tau_s_od, tau_t_val,
                            use_jvp_attn=use_jvp_attn)
                    tangent_t = torch.ones_like(tau_t_od)
                    log_D_st_offdiag, grad_tau_t_log_D_st_offdiag = torch.func.jvp(
                        forward_t, (tau_t_od,), (tangent_t,))
                    grad_tau_t_log_D_st_offdiag = stopgrad(grad_tau_t_log_D_st_offdiag)

                d_tau_by_d_t = self._d_tau_by_d_t(t_od)
                grad_t_log_D_st_offdiag = grad_tau_t_log_D_st_offdiag * d_tau_by_d_t

                with torch.no_grad():
                    D_st = log_D_st_offdiag.exp()
                    partial_t_D_st = D_st * grad_t_log_D_st_offdiag
                    X_st = ((1 - t_od) / (1 - s_od + 1e-8)) * x_s_od \
                           + ((t_od - s_od) / (1 - s_od + 1e-8)) * D_st
                    use_teacher_for_D_t = (
                        self.teacher_model is not None
                        and self.config.algo.use_teacher_for_D_t_lsd)
                    if use_teacher_for_D_t:
                        D_t__X_st = self.teacher_forward(X_st, tau_t_od).exp()
                    else:
                        D_t__X_st = self.forward(
                            X_st, tau_t_od, tau_t_od,
                            use_jvp_attn=False).exp()
                    offdiag_target = stopgrad(
                        D_t__X_st
                        - (t_od - s_od) * ((1 - t_od) / (1 - s_od + 1e-8))
                        * partial_t_D_st)
                    offdiag_target = entmax_bisect(
                        offdiag_target,
                        torch.tensor(
                            self.config.algo.entmax_temp_lsd,
                            dtype=torch.float32,
                            requires_grad=self.config.algo.backprop_entmax_temp_lsd,
                        ).to(self.device),
                        dim=-1,
                    )

                offdiag_loss = -(offdiag_target * log_D_st_offdiag).sum(dim=-1)
            else:
                log_D_st_offdiag = x_s.new_empty((0, L, self.vocab_size))
                offdiag_loss = x_s.new_empty((0, L))

            log_D_st = torch.zeros(B, L, self.vocab_size, device=self.device)
            log_D_st[idx_offdiag] = log_D_st_offdiag
            log_D_st[idx_diag] = log_D_st_diag

        loss = torch.zeros(B, L, device=self.device)
        
        if has_diag:
            loss[idx_diag] = diag_loss
            diag_loss_to_log = diag_loss.mean()
        else:
            diag_loss_to_log = loss.new_tensor(0.0)
        self.log('diag_loss', diag_loss_to_log, prog_bar=True, sync_dist=True)
        
        if has_offdiag:
            loss[idx_offdiag] = offdiag_loss
            offdiag_loss_to_log = offdiag_loss.mean()
        else:
            offdiag_loss_to_log = loss.new_tensor(0.0)
        self.log('offdiag_loss', offdiag_loss_to_log, prog_bar=True, sync_dist=True)
        self.log('loss', loss.mean(), prog_bar=True, sync_dist=True)

        if self.config.algo.learnable_loss_weighting is True:
            loss_weight = self.backbone.learnable_loss_weighting(tau_s, tau_t)
            loss_weight = loss_weight.unsqueeze(-1)
            loss = torch.exp(-loss_weight) * loss + loss_weight
            self.log('loss_weighted', loss.mean(), prog_bar=True, sync_dist=True)

        return loss

    @torch.no_grad()
    def generate_samples(self, num_samples, num_steps=None,
                         eps=1e-5):
        if num_steps is None:
            num_steps = self.config.sampling.steps
        gamma = getattr(self.config.sampling, 'gamma', 0.0)
        print(f"Sampling with {num_steps} steps")
        
        B = num_samples
        V = self.vocab_size
        L = self.num_tokens
        device = self.device

        tau_vals = torch.linspace(0.0, 1.0, num_steps + 1, device=device)


        z = torch.randn((num_samples, L, V), device=device, dtype=self.dtype)

        for i in range(num_steps):
            tau_curr = tau_vals[i]
            tau_next = tau_vals[i + 1]

            t_curr = self._tau_to_t(tau_curr.expand(B))

            t_next = self._tau_to_t(tau_next.expand(B))
            sigma_target = 1.0 - t_next

            sigma_tilde = sigma_target * torch.sqrt(torch.tensor(1.0 - gamma**2))
            t_tilde = 1.0 - sigma_tilde
            tau_tilde = self._t_to_tau(t_tilde)

            log_D_st_pred = self.forward(z, tau_curr.expand(B), tau_tilde)
            D_st_pred = log_D_st_pred.exp()

            if i == num_steps - 1:
                z = D_st_pred
                break

            weight_z = (1.0 - t_tilde.view(-1, 1, 1)) / (1.0 - t_curr.view(-1, 1, 1))
            weight_D = ((t_tilde.view(-1, 1, 1) - t_curr.view(-1, 1, 1))
                        / (1.0 - t_curr.view(-1, 1, 1)))
            z_tilde = weight_z * z + weight_D * D_st_pred

            if gamma > 0:
                noise_std = gamma * sigma_target.view(-1, 1, 1)
                mean_adjustment = sigma_tilde.view(-1, 1, 1) - sigma_target.view(-1, 1, 1)
                z = z_tilde + mean_adjustment * D_st_pred + noise_std * torch.randn_like(z)
            else:
                z = z_tilde
                
        return z.argmax(dim=-1)
