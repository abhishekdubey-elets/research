"""Week-1 runner: compute LPM (+ effective rank) per encoder -> results/lpm.csv.

Usage:
    python -m src.probe --config configs/week1.yaml
"""
from __future__ import annotations

import argparse
import csv
import os
from typing import List

import torch
import yaml

from .data import load_images
from .encoders import build_encoder
from .lpm import effective_rank, lpm_infonce, lpm_ridge, local_pool


def _banks(enc, images: List[torch.Tensor], window: int, max_patches: int, device: str):
    """Build row-aligned (local, global, target) patch banks across images."""
    local, glob, targ, all_tokens = [], [], [], []
    for x in images:
        x = x.to(device)
        z = enc.patch_tokens(x).float().cpu()          # [N, d]
        all_tokens.append(z)
        nb = local_pool(z, enc.grid_hw, window=window)  # [N, d]
        g = z.mean(0, keepdim=True).expand_as(z)        # [N, d] gist repeated
        local.append(nb); glob.append(g); targ.append(z)
    local = torch.cat(local); glob = torch.cat(glob); targ = torch.cat(targ)
    if local.shape[0] > max_patches:                    # subsample for tractability
        idx = torch.randperm(local.shape[0], generator=torch.Generator().manual_seed(0))[:max_patches]
        local, glob, targ = local[idx], glob[idx], targ[idx]
    erank = effective_rank(torch.cat(all_tokens))
    return local, glob, targ, erank


def run(config: dict) -> List[dict]:
    cfg_data, cfg_lpm = config["data"], config["lpm"]
    img_size = cfg_data["img_size"]
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    images = load_images(cfg_data.get("image_dir"), cfg_data["num_images"], img_size,
                         seed=config.get("seed", 0))

    rows = []
    for spec in config["panel"]["encoders"]:
        try:
            enc = build_encoder(spec, img_size=img_size)
        except Exception as e:  # noqa: BLE001
            print(f"[probe] SKIP {spec.get('name')}: {e}")
            continue
        local, glob, targ, erank = _banks(enc, images, cfg_lpm["window"],
                                          cfg_lpm["max_patches"], device)
        ridge = lpm_ridge(local, glob, targ, alpha=cfg_lpm["ridge_alpha"],
                          split=cfg_lpm["split"], seed=config.get("seed", 0))
        row = {"encoder": enc.name, "erank": round(erank, 3),
               "r2_local": round(ridge["r2_local"], 4),
               "r2_global": round(ridge["r2_global"], 4),
               "lpm_ridge": round(ridge["lpm"], 4)}
        if cfg_lpm.get("run_infonce", False):
            nce = lpm_infonce(local, glob, targ, steps=cfg_lpm["nce_steps"],
                              batch=cfg_lpm["nce_batch"], device=device,
                              seed=config.get("seed", 0))
            row["lpm_infonce"] = round(nce["lpm"], 4)
        print(f"[probe] {row}")
        rows.append(row)

    out = config["output"]["lpm_csv"]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if rows:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"[probe] wrote {len(rows)} rows -> {out}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        run(yaml.safe_load(f))


if __name__ == "__main__":
    main()
