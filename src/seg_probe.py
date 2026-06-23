"""Frozen-feature linear-decoder segmentation probe -> ADE20K mIoU anchors.

Protocol (deliberately simple + reproducible, the standard "linear probe"):
  1. Freeze the encoder. Extract patch-grid features once and cache them.
  2. Train ONLY a 1x1-conv head (d -> 150 classes) with cross-entropy.
  3. Upsample logits to the mask resolution; report mean IoU over the val set.

This produces the `miou` values H1 correlates against (src/analyze.py). The head
is the only trainable parameter set, so the number reflects the *frozen features'*
dense quality -- exactly what LPM is meant to predict.

Falls back to synthetic data when ADE20K is absent so the pipeline is runnable
anywhere (the synthetic mIoU is meaningless -- smoke test only).

Usage:
    python -m src.seg_probe --config configs/week1.yaml
"""
from __future__ import annotations

import argparse
import csv
import gc
import glob
import os
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import yaml
from PIL import Image

from .data import _IMAGENET_MEAN, _IMAGENET_STD, synthetic_images
from .encoders import build_encoder

NUM_CLASSES = 150
IGNORE = 255


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _img_tf(size: int):
    return T.Compose([
        T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(size), T.ToTensor(),
        T.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ])


def _mask_tf(size: int):
    return T.Compose([
        T.Resize(size, interpolation=T.InterpolationMode.NEAREST),
        T.CenterCrop(size),
    ])


def _load_pair(img_path: str, ann_path: str, img_size: int,
               mask_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    img = _img_tf(img_size)(Image.open(img_path).convert("RGB"))
    m = _mask_tf(mask_size)(Image.open(ann_path))
    mask = torch.from_numpy(__import__("numpy").array(m)).long()
    # ADE20K reduce_zero_label: 0 = unlabeled -> ignore; 1..150 -> 0..149.
    mask = torch.where(mask == 0, torch.full_like(mask, IGNORE + 1), mask) - 1
    mask = torch.where(mask == IGNORE, torch.full_like(mask, IGNORE), mask)
    return img, mask


def _list_pairs(root: str, split: str) -> List[Tuple[str, str]]:
    img_dir = os.path.join(root, "images", split)
    ann_dir = os.path.join(root, "annotations", split)
    pairs = []
    for ip in sorted(glob.glob(os.path.join(img_dir, "*.jpg"))):
        ap = os.path.join(ann_dir, os.path.splitext(os.path.basename(ip))[0] + ".png")
        if os.path.exists(ap):
            pairs.append((ip, ap))
    return pairs


def _synth_pairs(n: int, img_size: int, mask_size: int, seed: int):
    """Synthetic (image, mask) pairs: masks are coarse blobs => head can learn a bit."""
    imgs = synthetic_images(n, img_size, seed)
    out = []
    g = torch.Generator().manual_seed(seed + 1)
    for x in imgs:
        low = torch.randint(0, 6, (1, 1, mask_size // 8, mask_size // 8), generator=g).float()
        m = F.interpolate(low, size=(mask_size, mask_size), mode="nearest").squeeze().long()
        out.append((x, m))
    return out


# --------------------------------------------------------------------------- #
# Features / head / metric
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _grid_feats(enc, x: torch.Tensor, device: str) -> torch.Tensor:
    z = enc.patch_tokens(x.to(device)).float()        # [N, d]
    Hg, Wg = enc.grid_hw
    return z.reshape(Hg, Wg, -1).permute(2, 0, 1).cpu()  # [d, Hg, Wg]


def _confusion(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    keep = target != IGNORE
    p, t = pred[keep], target[keep]
    idx = t * NUM_CLASSES + p
    return torch.bincount(idx, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


def miou_from_confmat(conf: torch.Tensor) -> float:
    inter = conf.diag().double()
    union = conf.sum(0).double() + conf.sum(1).double() - inter
    present = union > 0
    if present.sum() == 0:
        return 0.0
    return float((inter[present] / union[present]).mean().item() * 100.0)


def _cached_feats(enc, images, split, img_size, device, cache_dir):
    """Extract (or load) frozen grid features [M, d, Hg, Wg], cached to disk.

    Cache key includes encoder name + split + count + img_size. Feature extraction
    is the CPU bottleneck; caching makes head-hyperparameter iteration cheap.
    """
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{enc.name}_{split}_{len(images)}_{img_size}.pt")
    if os.path.exists(path):
        print(f"[seg] cache hit: {path}")
        return torch.load(path)
    feats = torch.stack([_grid_feats(enc, x, device) for x in images])  # [M, d, Hg, Wg]
    torch.save(feats, path)
    return feats


def _train_eval(feats, masks, vfeats, vmasks, size, epochs, lr, batch, device, seed) -> float:
    """Train a BatchNorm + 1x1-conv head on cached features; return val mIoU.

    The BatchNorm makes the probe scale-invariant across encoders (critical: raw
    timm/MAE features are on very different scales than DINOv2's pre-normalized
    ones; without it the head collapses to a constant class). This is the standard
    MAE/DINO linear-probe recipe.
    """
    torch.manual_seed(seed)
    d = feats.shape[1]
    head = nn.Sequential(nn.BatchNorm2d(d, affine=False),
                         nn.Conv2d(d, NUM_CLASSES, 1)).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)

    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        order = torch.randperm(feats.shape[0], generator=g)
        for s in range(0, len(order), batch):
            bi = order[s:s + batch]
            fb = feats[bi].to(device)                               # [B, d, Hg, Wg]
            mb = torch.stack([masks[i] for i in bi]).to(device)     # [B, S, S]
            logits = F.interpolate(head(fb), size=(size, size),
                                   mode="bilinear", align_corners=False)
            loss = F.cross_entropy(logits, mb, ignore_index=IGNORE)
            opt.zero_grad(); loss.backward(); opt.step()

    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    head.eval()
    with torch.no_grad():
        for i in range(vfeats.shape[0]):
            f = vfeats[i:i + 1].to(device)
            logits = F.interpolate(head(f), size=(size, size),
                                   mode="bilinear", align_corners=False)
            conf += _confusion(logits.argmax(1).squeeze(0).cpu(), vmasks[i])
    return miou_from_confmat(conf)


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def run(config: dict) -> List[dict]:
    sp = config["seg_probe"]
    size = sp["img_size"]
    msize = sp.get("eval_size", size)   # mask/eval resolution (cheaper if < img_size)
    device = config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    root = sp.get("ade20k_root")
    seed = config.get("seed", 0)

    if root and os.path.isdir(os.path.join(root, "images")):
        tr_pairs = _list_pairs(root, "training")[: sp["num_train"]]
        va_pairs = _list_pairs(root, "validation")[: sp["num_val"]]
        train = [_load_pair(i, a, size, msize) for i, a in tr_pairs]
        val = [_load_pair(i, a, size, msize) for i, a in va_pairs]
        print(f"[seg] ADE20K: {len(train)} train / {len(val)} val (eval@{msize})")
    else:
        print(f"[seg] no ADE20K at {root!r}; SYNTHETIC smoke run (mIoU not meaningful)")
        train = _synth_pairs(sp["num_train"], size, msize, seed)
        val = _synth_pairs(sp["num_val"], size, msize, seed + 100)

    train_imgs = [x for x, _ in train]
    train_masks = [m for _, m in train]
    val_imgs = [x for x, _ in val]
    val_masks = [m for _, m in val]
    cache_dir = sp.get("feat_cache", "results/feat_cache")

    out = config["output"].get("miou_csv", "results/miou.csv")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    # Resume-safe + crash-safe: results are written incrementally, so a native
    # crash (OOM etc.) on one encoder never loses completed work and the last
    # CSV row pinpoints the encoder before the crasher. Re-running skips encoders
    # already in the CSV.
    done = {}
    if os.path.exists(out):
        with open(out) as f:
            done = {r["encoder"]: r["miou"] for r in csv.DictReader(f)}
        print(f"[seg] resuming; {len(done)} encoders already done")

    rows = [{"encoder": k, "miou": v} for k, v in done.items()]
    for spec in config["panel"]["encoders"]:
        name = spec.get("name")
        if name in done:
            print(f"[seg] skip (done): {name}"); continue
        try:
            enc = build_encoder(spec, img_size=size)
            trf = _cached_feats(enc, train_imgs, "train", size, device, cache_dir)
            vaf = _cached_feats(enc, val_imgs, "val", size, device, cache_dir)
            miou = _train_eval(trf, train_masks, vaf, val_masks, msize,
                               sp["epochs"], sp["lr"], sp["batch"], device, seed)
        except Exception as e:  # noqa: BLE001
            print(f"[seg] SKIP {name}: {e}"); continue
        print(f"[seg] {name}: mIoU={miou:.2f}", flush=True)
        rows.append({"encoder": name, "miou": round(miou, 2)})
        with open(out, "w", newline="") as f:                 # rewrite after each
            w = csv.DictWriter(f, fieldnames=["encoder", "miou"])
            w.writeheader(); w.writerows(rows)
        del enc, trf, vaf                                     # free per-encoder memory
        gc.collect()
    print(f"[seg] wrote {out} ({len(rows)} encoders)")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        run(yaml.safe_load(f))


if __name__ == "__main__":
    main()
