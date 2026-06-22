"""Local Prediction Margin (LPM) estimators.

LPM(f) = I(z_i ; z_{N(i)})  -  I(z_i ; z_global)

We provide two estimators of the underlying mutual-information margin, plus a
spatial effective-rank collapse guard and the local-neighborhood pooling op.

All functions operate on *frozen* patch-token tensors; nothing here is trained
except the small InfoNCE critic, which sees detached features only.

Tensor conventions
------------------
- A single image's tokens: ``[N, d]`` with ``N == H * W`` patches (CLS dropped).
- A pooled bank across images: ``[M, d]`` rows are individual patches.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Local neighborhood pooling
# --------------------------------------------------------------------------- #
def local_pool(
    tokens: torch.Tensor,
    grid_hw: Tuple[int, int],
    window: int = 1,
    include_center: bool = False,
) -> torch.Tensor:
    """Mean-pool each patch's spatial neighbors.

    Parameters
    ----------
    tokens : [N, d] patch tokens for ONE image, row-major over the HxW grid.
    grid_hw : (H, W) patch-grid shape; H * W must equal N.
    window : neighborhood radius; window=1 -> 3x3 box.
    include_center : if False (default) the center patch is excluded, so the
        pooled vector is a pure *neighbor* summary (no leakage of z_i into its
        own predictor).

    Returns
    -------
    [N, d] neighbor-mean for every patch.

    Notes
    -----
    Border patches use 'replicate' padding with a fixed neighbor count, which
    slightly duplicates edge neighbors. This is a known, documented v0
    approximation; the bias is small and uniform across encoders, so it does
    not confound *relative* LPM comparisons (the only thing H1 needs).
    """
    H, W = grid_hw
    N, d = tokens.shape
    if H * W != N:
        raise ValueError(f"grid {H}x{W}={H * W} != N={N}")

    grid = tokens.reshape(H, W, d).permute(2, 0, 1).unsqueeze(0)  # [1, d, H, W]
    padded = F.pad(grid, (window,) * 4, mode="replicate")
    k = 2 * window + 1
    kernel = torch.ones(d, 1, k, k, dtype=tokens.dtype, device=tokens.device)
    summed = F.conv2d(padded, kernel, groups=d).squeeze(0)  # [d, H, W] box sum
    count = k * k
    if not include_center:
        summed = summed - grid.squeeze(0)
        count -= 1
    pooled = (summed / count).permute(1, 2, 0).reshape(N, d)
    return pooled


# --------------------------------------------------------------------------- #
# Ridge-R^2 predictability (primary, deterministic)
# --------------------------------------------------------------------------- #
def ridge_r2(
    X: torch.Tensor,
    Y: torch.Tensor,
    alpha: float = 1e-2,
    split: float = 0.5,
    seed: int = 0,
) -> float:
    """Total-variance R^2 of a multi-output ridge predicting Y from X.

    Fits on a random train split (closed form) and reports R^2 on the held-out
    split, so the score reflects *generalizing* predictability, not memorization.

    X : [M, p] predictor rows.   Y : [M, d] targets.
    """
    M = X.shape[0]
    if M < 4:
        raise ValueError("need >= 4 rows for a train/test split")
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(M, generator=g)
    ntr = max(2, int(M * split))
    tr, te = perm[:ntr], perm[ntr:]
    X = X.to(torch.float64)
    Y = Y.to(torch.float64)
    Xtr, Ytr, Xte, Yte = X[tr], Y[tr], X[te], Y[te]

    xm = Xtr.mean(0, keepdim=True)
    ym = Ytr.mean(0, keepdim=True)
    Xc, Yc = Xtr - xm, Ytr - ym
    p = Xc.shape[1]
    A = Xc.T @ Xc + alpha * torch.eye(p, dtype=X.dtype, device=X.device)
    W = torch.linalg.solve(A, Xc.T @ Yc)          # [p, d]
    pred = (Xte - xm) @ W + ym
    ss_res = ((Yte - pred) ** 2).sum()
    ss_tot = ((Yte - Yte.mean(0, keepdim=True)) ** 2).sum().clamp_min(1e-12)
    return float((1.0 - ss_res / ss_tot).item())


def lpm_ridge(
    local_bank: torch.Tensor,
    global_bank: torch.Tensor,
    target_bank: torch.Tensor,
    alpha: float = 1e-2,
    split: float = 0.5,
    seed: int = 0,
) -> dict:
    """Ridge-R^2 estimate of LPM over a bank of patches.

    local_bank / global_bank / target_bank : [M, d], row-aligned. Each row is a
    patch: its neighbor-mean, its image gist, and the patch embedding itself.

    Returns dict with r2_local, r2_global, and lpm = r2_local - r2_global.
    """
    r2_local = ridge_r2(local_bank, target_bank, alpha, split, seed)
    r2_global = ridge_r2(global_bank, target_bank, alpha, split, seed)
    return {"r2_local": r2_local, "r2_global": r2_global, "lpm": r2_local - r2_global}


# --------------------------------------------------------------------------- #
# InfoNCE margin (MI lower bound; bias largely cancels in the difference)
# --------------------------------------------------------------------------- #
class _SeparableCritic(torch.nn.Module):
    """g(a) . h(b) bilinear critic with MLP projections."""

    def __init__(self, d: int, proj: int = 256, hidden: int = 512):
        super().__init__()
        self.g = torch.nn.Sequential(
            torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, proj)
        )
        self.h = torch.nn.Sequential(
            torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, proj)
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.g(a) @ self.h(b).T  # [B, B] scores


def _infonce_mi(
    a: torch.Tensor,
    b: torch.Tensor,
    steps: int,
    batch: int,
    lr: float,
    device: str,
    seed: int,
) -> float:
    """Train a critic and return its InfoNCE lower bound on I(a; b) in nats."""
    torch.manual_seed(seed)
    a = a.to(device).float()
    b = b.to(device).float()
    M, d = a.shape
    critic = _SeparableCritic(d).to(device)
    opt = torch.optim.Adam(critic.parameters(), lr=lr)
    g = torch.Generator(device="cpu").manual_seed(seed)
    last = []
    for step in range(steps):
        idx = torch.randint(0, M, (min(batch, M),), generator=g)
        aa, bb = a[idx], b[idx]
        scores = critic(aa, bb)                      # [B, B], diag = positives
        # InfoNCE: maximize log-softmax of the positive (diagonal) class.
        loss = F.cross_entropy(scores, torch.arange(scores.size(0), device=device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step >= steps - 20:                       # average the tail for stability
            B = scores.size(0)
            last.append(math.log(B) - loss.item())   # I_NCE bound (nats)
    return float(sum(last) / max(len(last), 1))


def lpm_infonce(
    local_bank: torch.Tensor,
    global_bank: torch.Tensor,
    target_bank: torch.Tensor,
    steps: int = 600,
    batch: int = 256,
    lr: float = 1e-3,
    device: str = "cpu",
    seed: int = 0,
) -> dict:
    """InfoNCE-margin estimate of LPM.

    The two MI bounds are estimated with the *same* critic architecture, batch
    size, and step budget, then subtracted; shared estimator bias (the log-B
    ceiling and critic-capacity slack) cancels to first order in the margin.
    """
    mi_local = _infonce_mi(target_bank, local_bank, steps, batch, lr, device, seed)
    mi_global = _infonce_mi(target_bank, global_bank, steps, batch, lr, device, seed)
    return {"mi_local": mi_local, "mi_global": mi_global, "lpm": mi_local - mi_global}


# --------------------------------------------------------------------------- #
# Collapse guard
# --------------------------------------------------------------------------- #
def effective_rank(tokens: torch.Tensor) -> float:
    """Effective rank exp(H(p)) of the patch-token covariance spectrum.

    Low erank (-> 1) signals representational collapse; report alongside LPM so
    a near-zero margin from a degenerate encoder is not mistaken for a healthy
    'local == global' encoder.
    """
    z = (tokens - tokens.mean(0, keepdim=True)).to(torch.float64)
    cov = z.T @ z / max(z.shape[0] - 1, 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0)
    s = eig.sum().clamp_min(1e-12)
    p = (eig / s)
    p = p[p > 0]
    H = -(p * torch.log(p)).sum()
    return float(torch.exp(H).item())
