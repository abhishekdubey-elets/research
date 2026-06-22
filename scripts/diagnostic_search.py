"""Decisive cheap check: do ANY frozen-feature statistics predict dense mIoU?

Loads the cached val features + miou_wide.csv (no re-extraction) and correlates
several candidate diagnostics with mIoU. If none correlate, the 'free diagnostic'
premise itself is wrong and we pivot; if one does, the diagnostic paper survives
with a different metric than LPM.
"""
import csv
import glob
import os
import sys

import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, ".")
from src.lpm import effective_rank, local_pool, lpm_ridge  # noqa: E402

CACHE = "results/feat_cache"
EXCLUDE = {"random_vit"}
MAXP = 20000


def metrics(feats):
    M, d, H, W = feats.shape
    loc, glo, tar, cos = [], [], [], []
    for i in range(M):
        z = feats[i].reshape(d, H * W).T            # [N, d]
        nb = local_pool(z, (H, W))
        loc.append(nb)
        glo.append(z.mean(0, keepdim=True).expand_as(z))
        tar.append(z)
        zn, nbn = F.normalize(z, dim=1), F.normalize(nb, dim=1)
        cos.append((zn * nbn).sum(1).mean())        # neighbor cosine (smoothness)
    loc, glo, tar = torch.cat(loc), torch.cat(glo), torch.cat(tar)
    idx = torch.randperm(loc.shape[0])[:MAXP]
    base = lpm_ridge(loc[idx], glo[idx], tar[idx])
    mu, sd = tar.mean(0, keepdim=True), tar.std(0, keepdim=True) + 1e-6
    white = lpm_ridge(((loc - mu) / sd)[idx], ((glo - mu) / sd)[idx], ((tar - mu) / sd)[idx])
    return {"lpm": base["lpm"], "r2_local": base["r2_local"], "r2_global": base["r2_global"],
            "lpm_white": white["lpm"], "erank": effective_rank(tar[idx]),
            "neigh_cos": float(torch.stack(cos).mean())}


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

    keys = ["lpm", "lpm_white", "r2_local", "r2_global", "erank", "neigh_cos"]
    print(f"{'encoder':20s} " + " ".join(f"{k:>10s}" for k in keys) + f"{'mIoU':>8s}")
    for r in sorted(rows, key=lambda r: -r["miou"]):
        print(f"{r['encoder']:20s} " + " ".join(f"{r[k]:10.3f}" for k in keys) + f"{r['miou']:8.2f}")

    y = [r["miou"] for r in rows]
    print(f"\nSpearman vs mIoU (n={len(rows)}):")
    for k in keys:
        rho, p = stats.spearmanr([r[k] for r in rows], y)
        flag = "  <-- correlates" if abs(rho) >= 0.6 and p < 0.1 else ""
        print(f"  {k:12s} rho={rho:+.3f}  p={p:.3f}{flag}")


if __name__ == "__main__":
    main()
