"""
Experiment 9 (rebuttal E1): do the paper's theory claims hold for a learned map?

paper setting, small enough to compute everything exactly:
  x0 ~ N(0, sigma^2 I_D), D = L*V; x1 drawn from weights pi over vertex configs;
  linear interpolant I_t = (1-t) x0 + t x1; autonomous field
  b(x) = int mu_t(x) b_t(x) dt / int mu_t(x) dt, computed by quadrature.
true transport map T(x0) = endpoint of dx/ds = b(x), by euler integration.

T_theta is trained on the transport loss (stop-gradient euler target, eq. 13)
plus the boundary loss only, in two parameterizations:
  ident   : T(x) = x + g(x), g zero-initialized (X^(0) = id, as in sec. 4.1)
  softmax : T(x) = softmax(f(x)) per position (as in the paper)

reports, per setting:
  (a) truncated flow: for checkpoints along training, the distance from
      T^(n)(x0) to the nearest point of the true trajectory X_s(x0), the
      per-point best s*, and the correlation of s* with the occupation nu(x0)
  (b) basin agreement of the trained map with true T and with argmax(x0),
      and the total-variation distance of each map's pushforward from pi
  (c) semi-gradient residual E_nu |b . grad T|^2 for the trained map and for
      softmax(x / eps) (smoothed argmax) as eps -> 0

settings: uniform control (T = argmax by symmetry), skewed L=1 V=3, and
correlated L=2 V=4.
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)


class Target:
    """exact autonomous field for a finite set of vertex configs."""

    def __init__(self, L, V, pi, sigma=1.0, n_quad=600, u_max=16.0):
        self.L, self.V, self.D = L, V, L * V
        self.sigma = sigma
        configs = np.array(np.meshgrid(*[np.arange(V)] * L, indexing='ij'))
        configs = configs.reshape(L, -1).T                       # (M, L)
        self.config_ids = torch.tensor(configs)
        C = torch.zeros(len(configs), L, V)
        C.scatter_(2, self.config_ids.unsqueeze(-1), 1.0)
        self.C = C.reshape(len(configs), self.D)                 # (M, D)
        self.log_pi = torch.log(torch.as_tensor(pi, dtype=torch.float64))
        # substitution t = 1 - exp(-u) resolves the spike near t -> 1
        u = torch.linspace(0.0, u_max, n_quad)
        du = u[1] - u[0]
        w = torch.full_like(u, du)
        w[0] = w[-1] = du / 2
        self.t = 1.0 - torch.exp(-u)
        self.log_w = torch.log(w) - u                            # dt = e^-u du

    def _log_terms(self, x):
        # log[ pi_k N(x; t c_k, (1-t)^2 sigma^2 I) w_g ], shape (B, M, G)
        s = (1.0 - self.t) * self.sigma                          # (G,)
        diff = x[:, None, None, :] - self.t[None, None, :, None] * self.C[None, :, None, :]
        sq = (diff ** 2).sum(-1)                                 # (B, M, G)
        return (self.log_pi[None, :, None] + self.log_w[None, None, :]
                - self.D * torch.log(s)[None, None, :] - 0.5 * self.D * math.log(2 * math.pi)
                - sq / (2 * s[None, None, :] ** 2))

    @torch.no_grad()
    def b(self, x, chunk=2048):
        out = []
        for xs in x.split(chunk):
            lt = self._log_terms(xs)
            m = lt.amax(dim=(1, 2), keepdim=True)
            e = torch.exp(lt - m)
            Z = e.sum(dim=(1, 2))                                # (B,)
            A = (e / (1.0 - self.t)[None, None, :]).sum(-1)      # (B, M)
            out.append((A @ self.C - A.sum(-1, keepdim=True) * xs) / Z[:, None])
        return torch.cat(out)

    @torch.no_grad()
    def log_nu(self, x, chunk=2048):
        return torch.cat([torch.logsumexp(self._log_terms(xs).flatten(1), dim=1)
                          for xs in x.split(chunk)])

    def sample(self, n, gen):
        x0 = self.sigma * torch.randn(n, self.D, generator=gen)
        k = torch.multinomial(self.log_pi.exp(), n, replacement=True, generator=gen)
        return x0, self.C[k]

    def decode(self, y):
        """per-position argmax -> config index."""
        ids = y.reshape(-1, self.L, self.V).argmax(-1)           # (B, L)
        mult = self.V ** torch.arange(self.L - 1, -1, -1)
        return (ids * mult).sum(-1)


@torch.no_grad()
def integrate(target, x0, h=0.01, s_max=20.0, tol=1e-3, every=5):
    """euler on dx/ds = b(x). returns endpoint config ids and a trajectory
    sampled every `every` steps, shape (S, B, D)."""
    x = x0.clone()
    done = torch.zeros(len(x), dtype=torch.bool)
    traj = [x.clone()]
    for i in range(int(s_max / h)):
        active = ~done
        if active.any():
            x[active] = x[active] + h * target.b(x[active])
            dist = torch.cdist(x, target.C).min(-1).values
            done = done | (dist < tol)
        if (i + 1) % every == 0:
            traj.append(x.clone())
    return target.decode(x), torch.stack(traj), done


class MapNet(nn.Module):
    def __init__(self, D, L, V, param, hidden=256, depth=4):
        super().__init__()
        self.L, self.V, self.param = L, V, param
        layers, d = [], D
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, D)
        if param == 'ident':
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x):
        g = self.head(self.body(x))
        if self.param == 'ident':
            return x + g
        return g.reshape(-1, self.L, self.V).softmax(-1).reshape(-1, self.L * self.V)


def train(target, param, steps, batch, lr, eta, ckpt_steps, seed, t_anchor=None):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = MapNet(target.D, target.L, target.V, param)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    snaps = {}
    for step in range(1, steps + 1):
        x0, x1 = target.sample(batch, gen)
        t = torch.rand(batch, 1, generator=gen)
        I = (1 - t) * x0 + t * x1
        idot = x1 - x0
        pred, jvp = torch.func.jvp(net, (I,), (idot,))
        tgt = (pred + eta * jvp).detach()
        transport = ((pred - tgt) ** 2).sum(-1).mean()
        out1 = net(x1)
        if param == 'ident':
            bnd = ((out1 - x1) ** 2).sum(-1).mean()
        else:
            p = out1.reshape(-1, target.L, target.V).clamp_min(1e-9)
            bnd = -(x1.reshape(-1, target.L, target.V) * p.log()).sum((-1, -2)).mean()
        loss = transport + bnd
        if t_anchor is not None:
            # anchor loss (sec. 4.3): pin T(I_t) -> x1 for t > t_anchor
            gate = (t.squeeze(-1) > t_anchor).double()
            if param == 'ident':
                anc = ((pred - x1) ** 2).sum(-1)
            else:
                q = pred.reshape(-1, target.L, target.V).clamp_min(1e-9)
                anc = -(x1.reshape(-1, target.L, target.V) * q.log()).sum((-1, -2))
            loss = loss + (gate * anc).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in ckpt_steps:
            snaps[step] = {k: v.clone() for k, v in net.state_dict().items()}
            print(f'  [{param}] step {step} transport {transport.item():.3e} '
                  f'bnd {bnd.item():.3e}', flush=True)
    return net, snaps


def tv(ids, M, log_pi):
    freq = torch.bincount(ids, minlength=M).double() / len(ids)
    return 0.5 * (freq - log_pi.exp()).abs().sum().item()


def residual(target, fn, x):
    """semi-gradient residual E_nu |b . grad T|^2 at points x ~ nu."""
    b = target.b(x)
    _, jvp = torch.func.jvp(fn, (x,), (b,))
    return (jvp ** 2).sum(-1).mean().item()


def sample_nu(target, n, gen):
    x0, x1 = target.sample(n, gen)
    t = torch.rand(n, 1, generator=gen)
    return (1 - t) * x0 + t * x1


def run_setting(name, L, V, pi, args):
    print(f'\n=== {name}: L={L} V={V} pi={np.round(pi, 3).tolist()}', flush=True)
    target = Target(L, V, pi, sigma=args.sigma)
    M = len(target.C)
    gen = torch.Generator().manual_seed(1234)
    x0_test, _ = target.sample(args.n_test, gen)

    t0 = time.time()
    T_true, traj, done = integrate(target, x0_test)
    print(f'  ode: {time.time() - t0:.0f}s, converged {done.double().mean():.4f}', flush=True)
    argmax_ids = target.decode(x0_test)
    res = {
        'setting': name, 'L': L, 'V': V, 'pi': list(map(float, pi)),
        'ode_converged': done.double().mean().item(),
        'frac_true_T_neq_argmax': (T_true != argmax_ids).double().mean().item(),
        'tv_pushforward_true_T': tv(T_true, M, target.log_pi),
        'tv_pushforward_argmax': tv(argmax_ids, M, target.log_pi),
        'params': {},
    }
    log_nu = target.log_nu(x0_test)
    x_nu = sample_nu(target, args.n_test, gen)

    # (c) smoothed argmax residual vs eps
    res['residual_softmax_eps'] = {}
    for eps in args.eps:
        def sm(x, eps=eps):
            return (x.reshape(-1, L, V) / eps).softmax(-1).reshape(-1, L * V)
        res['residual_softmax_eps'][str(eps)] = residual(target, sm, x_nu)

    ckpt_steps = sorted(set(int(s) for s in np.unique(np.geomspace(
        min(10, args.steps), args.steps, args.n_ckpt).astype(int))) | {args.steps})
    t_anchor = None
    if args.anchor:
        # theorem 4.1 with a = 1
        t_anchor = 1.0 - 1.0 / (1.0 + args.sigma * math.sqrt(2 * math.log(V)))
        res['t_anchor'] = t_anchor
        print(f'  anchor at t* = {t_anchor:.3f}', flush=True)
    for param in args.params:
        net, snaps = train(target, param, args.steps, args.batch, args.lr,
                           args.eta, set(ckpt_steps), seed=0, t_anchor=t_anchor)
        curve = []
        for step in ckpt_steps:
            net.load_state_dict(snaps[step])
            with torch.no_grad():
                y = net(x0_test)
                d = ((traj - y[None]) ** 2).sum(-1).sqrt()   # (S, B)
                dmin, smin = d.min(0)
                path_len = (traj[1:] - traj[:-1]).norm(dim=-1).sum(0)
                s_star = smin.double() * 0.05
                rel = (dmin / path_len.clamp_min(1e-9))
                corr = np.corrcoef(s_star.numpy(), log_nu.numpy())[0, 1]
                yy = net(y)
                # semigroup check: T(T(x0)) vs X_{2 s*}(x0)
                idx2 = (2 * smin).clamp_max(traj.shape[0] - 1)
                x2s = traj[idx2, torch.arange(len(y))]
                semi = (yy - x2s).norm(dim=-1)
            curve.append({
                'step': step,
                'dist_to_traj_median': dmin.median().item(),
                'dist_to_traj_rel_median': rel.median().item(),
                's_star_median': s_star.median().item(),
                's_star_iqr': (s_star.quantile(0.75) - s_star.quantile(0.25)).item(),
                'corr_s_star_log_nu': float(corr),
                'semigroup_err_median': semi.median().item(),
                'basin_agree_true_T': (target.decode(y) == T_true).double().mean().item(),
            })
        net.load_state_dict(snaps[args.steps])
        with torch.no_grad():
            ids = target.decode(net(x0_test))
        res['params'][param] = {
            'curve': curve,
            'final_agree_true_T': (ids == T_true).double().mean().item(),
            'final_agree_argmax': (ids == argmax_ids).double().mean().item(),
            'final_tv_pushforward': tv(ids, M, target.log_pi),
            'final_residual': residual(target, net, x_nu),
        }
        f = res['params'][param]
        print(f'  [{param}] agree T {f["final_agree_true_T"]:.4f} '
              f'agree argmax {f["final_agree_argmax"]:.4f} tv {f["final_tv_pushforward"]:.4f} '
              f'residual {f["final_residual"]:.3e}', flush=True)
    print(f'  true T != argmax on {res["frac_true_T_neq_argmax"]:.4f}; '
          f'tv true T {res["tv_pushforward_true_T"]:.4f}, '
          f'tv argmax {res["tv_pushforward_argmax"]:.4f}', flush=True)
    print('  smoothed-argmax residual: ' + ', '.join(
        f'eps={k}: {v:.3e}' for k, v in res['residual_softmax_eps'].items()), flush=True)
    return res


def correlated_pi(V, base, couple):
    w = np.outer(base, np.ones(V)) * np.exp(couple * np.eye(V))
    return (w / w.sum()).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--eta', type=float, default=1.0)
    ap.add_argument('--sigma', type=float, default=1.0)
    ap.add_argument('--n_test', type=int, default=4000)
    ap.add_argument('--n_ckpt', type=int, default=12)
    ap.add_argument('--eps', type=float, nargs='+', default=[1.0, 0.3, 0.1, 0.03, 0.01])
    ap.add_argument('--settings', nargs='+', default=['uniform', 'skewed', 'correlated'])
    ap.add_argument('--params', nargs='+', default=['ident', 'softmax'])
    ap.add_argument('--anchor', action='store_true')
    ap.add_argument('--out', default='exp9_rebuttal_theory.json')
    args = ap.parse_args()

    settings = {
        'uniform': (1, 3, np.ones(3) / 3),
        'skewed': (1, 3, np.array([0.6, 0.3, 0.1])),
        'correlated': (2, 4, correlated_pi(4, np.array([0.4, 0.3, 0.2, 0.1]), 2.0)),
    }
    results = [run_setting(s, *settings[s], args) for s in args.settings]
    with open(args.out, 'w') as f:
        json.dump({'args': vars(args), 'results': results}, f, indent=1)
    print(f'\nwrote {args.out}')


if __name__ == '__main__':
    main()
