"""PINN with hard initial/boundary conditions for the forward and inverse heat problem.

Ansatz: u(x, t) = u0(x) + tau * x * (1 - x) * N(x, tau), tau = t / T.
It satisfies u(x, 0) = u0(x) and u(0, t) = u(1, t) = 0 exactly, so the loss only
contains the PDE residual (and, for the inverse problem, the data misfit).
"""

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .heat import Problem


@dataclass(frozen=True)
class PinnConfig:
    width: int = 32
    depth: int = 3
    n_collocation: int = 1000
    lr: float = 1e-3
    data_weight: float = 10.0
    alpha_warmup: int = 0  # inverse: alpha frozen at its initial value for these iterations
    lr_milestones: tuple[int, ...] = ()  # fixed iterations where lr drops 10x; budget-independent


class HardPinn(nn.Module):
    def __init__(self, problem: Problem, cfg: PinnConfig):
        super().__init__()
        layers, d = [], 2
        for _ in range(cfg.depth):
            layers += [nn.Linear(d, cfg.width), nn.Tanh()]
            d = cfg.width
        self.net = nn.Sequential(*layers, nn.Linear(d, 1))
        self.k = torch.arange(1, len(problem.coeffs) + 1, dtype=torch.float64)
        self.b = torch.tensor(problem.coeffs, dtype=torch.float64)

    def forward(self, x, tau):
        u0 = (self.b * torch.sin(torch.pi * self.k * x)).sum(-1, keepdim=True)
        return u0 + tau * x * (1 - x) * self.net(torch.cat([2 * x - 1, 2 * tau - 1], -1))


def _col(a):
    return torch.as_tensor(np.asarray(a, float).reshape(-1, 1), dtype=torch.float64)


def train_pinn(problem: Problem, cfg: PinnConfig, iters, seed, *, alpha=None, data=None,
               checkpoints=(), on_checkpoint=None):
    """Adam training for a fixed iteration budget.

    Forward: pass a known `alpha`. Inverse: pass `data=(x, t, y)`; alpha is then learned as
    lo + (hi - lo) * sigmoid(theta), starting at the midpoint of the prior bounds.
    `on_checkpoint(iteration, train_seconds, predict, alpha)` is called at each checkpoint.
    train_seconds is cumulative wall time from the start of this call (model and collocation
    setup included) excluding time spent inside earlier checkpoint callbacks.
    Returns (predict, alpha_hat, train_seconds, final_loss).
    """
    start, paused = time.perf_counter(), 0.0
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = HardPinn(problem, cfg).double()
    xc = torch.rand(cfg.n_collocation, 1, generator=gen, dtype=torch.float64).requires_grad_()
    tc = torch.rand(cfg.n_collocation, 1, generator=gen, dtype=torch.float64).requires_grad_()
    params = list(model.parameters())
    lo, hi = problem.alpha_bounds
    if alpha is None:
        theta = torch.zeros((), dtype=torch.float64, requires_grad=True)
        params.append(theta)
        get_alpha = lambda: lo + (hi - lo) * torch.sigmoid(theta)  # noqa: E731
        xd, td, yd = (_col(a) for a in data)
        td = td / problem.t_final
    else:
        get_alpha = lambda: torch.tensor(alpha, dtype=torch.float64)  # noqa: E731
    opt = torch.optim.Adam(params, lr=cfg.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, list(cfg.lr_milestones), gamma=0.1)

    def predict(x, t):
        with torch.no_grad():
            u = model(_col(x), _col(t) / problem.t_final)
        return u.numpy().reshape(np.shape(x))

    checkpoints = set(checkpoints)
    for it in range(1, iters + 1):
        opt.zero_grad()
        u = model(xc, tc)
        u_tau, u_x = torch.autograd.grad(u.sum(), (tc, xc), create_graph=True)
        u_xx = torch.autograd.grad(u_x.sum(), xc, create_graph=True)[0]
        # Residual scaled by T: u_tau - alpha * T * u_xx is O(1) for this problem.
        loss = ((u_tau - get_alpha() * problem.t_final * u_xx) ** 2).mean()
        if alpha is None:
            loss = loss + cfg.data_weight * ((model(xd, td) - yd) ** 2).mean()
        loss.backward()
        if alpha is None and it <= cfg.alpha_warmup:
            theta.grad = None  # Adam skips parameters without gradients
        opt.step()
        sched.step()
        if on_checkpoint and it in checkpoints:
            pause = time.perf_counter()
            on_checkpoint(it, pause - start - paused, predict, get_alpha().item())
            paused += time.perf_counter() - pause
    return predict, get_alpha().item(), time.perf_counter() - start - paused, loss.item()
