"""Expanded diagnostic battery (negative-result paper, claim 1 + 5).

Computes ~10 frozen-feature statistics one would PLAUSIBLY expect to predict dense
transfer, correlates each with mIoU, and tests whether ANY linear COMBINATION
predicts mIoU (leave-one-out ridge). If even the joint model fails to generalize
(LOO R^2 <= 0), the negative claim is strong: it's not that we picked the wrong
single statistic -- frozen global feature statistics simply don't carry dense quality.

Runs on cached val features (results/feat_cache) -> near-zero compute.
"""
import csv
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, ".")
from src.lpm import effective_rank, local_pool, lpm_ridge  # noqa: E402

CACHE = "results/feat_cache"
EXCLUDE = {"random_vit"}
MAXP = 20000


def _cov_spectrum(z):
    zc = (z - z.mean(0, keepdim=True)).to(torch.float64)
    eig = torch.linalg.eigvalsh(zc.T @ zc / max(z.shape[0] - 1, 1)).clamp_min(0)
    return eig / eig.sum().clamp_min(1e-12)


def metrics(feats):
    M, d, H, W = feats.shape
    loc, glo, tar, cos1, cos2, unif, normcv = [], [], [], [], [], [], []
    g = torch.Generator().manual_seed(0)
    for i in range(M):
        z = feats[i].reshape(d, H * W).T                     # [N, d]
        loc.append(local_pool(z, (H, W), window=1))
        glo.append(z.mean(0, keepdim=True).expand_as(z))
        tar.append(z)
        zn = F.normalize(z, dim=1)
        cos1.append((zn * F.normalize(local_pool(z, (H, W), 1), 1)).sum(1).mean())
        cos2.append((zn * F.normalize(local_pool(z, (H, W), 2), 1)).sum(1).mean())
        idx = torch.randint(0, z.shape[0], (256,), generator=g)
        unif.append((zn[idx] @ zn[idx].T).mean())            # token uniformity (collapse)
        nrm = z.norm(dim=1)
        normcv.append((nrm.std() / (nrm.mean() + 1e-6)))     # norm coeff. of variation
    loc, glo, tar = torch.cat(loc), torch.cat(glo), torch.cat(tar)
    sub = torch.randperm(loc.shape[0])[:MAXP]
    base = lpm_ridge(loc[sub], glo[sub], tar[sub])
    p = _cov_spectrum(tar[sub])
    return {
        "lpm": base["lpm"], "r2_local": base["r2_local"], "r2_global": base["r2_global"],
        "erank": effective_rank(tar[sub]),
        "anisotropy": float(p.max()),                        # top-eig fraction
        "neigh_cos1": float(torch.stack(cos1).mean()),
        "neigh_cos2": float(torch.stack(cos2).mean()),
        "uniformity": float(torch.stack(unif).mean()),
        "norm_cv": float(torch.stack(normcv).mean()),
    }


def loo_ridge_r2(X, y, alpha=1.0):
    """Leave-one-out ridge R^2 (does a linear combo of metrics generalize?)."""
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    n, p = X.shape
    preds = np.zeros(n)
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        Xt, yt = X[tr], y[tr]
        w = np.linalg.solve(Xt.T @ Xt + alpha * np.eye(p), Xt.T @ (yt - yt.mean()))
        preds[i] = X[i] @ w + yt.mean()
    ss_res = ((y - preds) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot, preds


def main():
    miou = {r["encoder"]: float(r["miou"]) for r in csv.DictReader(open("results/miou_wide.csv"))}
    rows = []
    for f in sorted(glob.glob(os.path.join(CACHE, "*_val_*.pt"))):
        name = os.path.basename(f).split("_val_")[0]
        if name in EXCLUDE or name not in miou:
            continue
        m = metrics(torch.load(f))
        m["encoder"], m["miou"] = name, miou[name]
        rows.append(m)

    keys = ["lpm", "r2_local", "r2_global", "erank", "anisotropy",
            "neigh_cos1", "neigh_cos2", "uniformity", "norm_cv"]
    y = np.array([r["miou"] for r in rows])
    print(f"n={len(rows)} encoders\n")
    print(f"Spearman vs mIoU:")
    for k in keys:
        rho, p = stats.spearmanr([r[k] for r in rows], y)
        flag = "  <-- correlates" if abs(rho) >= 0.6 and p < 0.1 else ""
        print(f"  {k:12s} rho={rho:+.3f}  p={p:.3f}{flag}")

    X = np.array([[r[k] for k in keys] for r in rows])
    r2, _ = loo_ridge_r2(X, y)
    print(f"\nJOINT linear predictor (all {len(keys)} metrics), leave-one-out R^2 = {r2:+.3f}")
    print("  (R^2 <= 0 => no linear combination predicts mIoU better than the mean.)")


if __name__ == "__main__":
    main()
