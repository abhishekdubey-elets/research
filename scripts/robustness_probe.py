"""mIoU-proxy robustness (negative-result paper, claim 4).

Defeats the "your CPU mIoU is just noise" objection: re-probe every encoder under
several head/eval protocols (using CACHED features -> cheap) and show the encoder
RANKING is stable across protocols. If rankings agree (high pairwise Spearman),
the proxy is trustworthy for the ordering our negative claim relies on -- and the
LPM-vs-mIoU null holds under every protocol.

Reuses seg_probe internals; cached features mean no re-extraction.
"""
import csv
import os
import sys

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, ".")
from src.encoders import build_encoder  # noqa: E402
from src.seg_probe import _cached_feats, _list_pairs, _load_pair, _train_eval  # noqa: E402
import yaml  # noqa: E402

PROTOCOLS = [
    {"name": "base",   "eval_size": 112, "epochs": 30, "lr": 0.003},
    {"name": "hi_res", "eval_size": 160, "epochs": 30, "lr": 0.003},
    {"name": "long_lo","eval_size": 112, "epochs": 60, "lr": 0.001},
]


def main():
    cfg = yaml.safe_load(open("configs/week1_wide.yaml"))
    sp = cfg["seg_probe"]
    root, img_size = sp["ade20k_root"], sp["img_size"]
    device = "cpu"
    cache = sp.get("feat_cache", "results/feat_cache")
    lpm = {r["encoder"]: float(r["lpm_ridge"]) for r in csv.DictReader(open("results/lpm_wide.csv"))}

    tr_pairs = _list_pairs(root, "training")[: sp["num_train"]]
    va_pairs = _list_pairs(root, "validation")[: sp["num_val"]]
    specs = [s for s in cfg["panel"]["encoders"] if s["name"] not in cfg["panel"].get("exclude", [])]

    results = {p["name"]: {} for p in PROTOCOLS}
    for spec in specs:
        try:
            enc = build_encoder(spec, img_size=img_size)
        except Exception as e:  # noqa: BLE001
            print(f"SKIP {spec['name']}: {e}"); continue
        # cached features are eval-size-independent (extracted at img_size)
        train_imgs = [_load_pair(i, a, img_size, PROTOCOLS[0]["eval_size"])[0] for i, a in tr_pairs]
        val_imgs = [_load_pair(i, a, img_size, PROTOCOLS[0]["eval_size"])[0] for i, a in va_pairs]
        trf = _cached_feats(enc, train_imgs, "train", img_size, device, cache)
        vaf = _cached_feats(enc, val_imgs, "val", img_size, device, cache)
        for p in PROTOCOLS:
            es = p["eval_size"]
            tm = [_load_pair(i, a, img_size, es)[1] for i, a in tr_pairs]
            vm = [_load_pair(i, a, img_size, es)[1] for i, a in va_pairs]
            miou = _train_eval(trf, tm, vaf, vm, es, p["epochs"], p["lr"], sp["batch"], device, 0)
            results[p["name"]][enc.name] = miou
            print(f"[{p['name']:7s}] {enc.name:20s} mIoU={miou:.2f}")

    names = sorted(results["base"].keys())
    print("\n=== ranking stability (Spearman between protocols) ===")
    pn = [p["name"] for p in PROTOCOLS]
    for a in range(len(pn)):
        for b in range(a + 1, len(pn)):
            xa = [results[pn[a]][n] for n in names]
            xb = [results[pn[b]][n] for n in names]
            rho, _ = stats.spearmanr(xa, xb)
            print(f"  {pn[a]} vs {pn[b]}: rho={rho:+.3f}")

    print("\n=== LPM-vs-mIoU null under each protocol ===")
    for p in pn:
        xl = [lpm[n] for n in names]
        ym = [results[p][n] for n in names]
        rho, pv = stats.spearmanr(xl, ym)
        print(f"  {p:7s}: rho(LPM,mIoU)={rho:+.3f}  p={pv:.3f}")


if __name__ == "__main__":
    main()
