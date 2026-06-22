"""Image loading for the Week-1 probe.

Week 1 needs IMAGES ONLY (no masks) -- LPM is computed from frozen features.
Point `image_dir` at ADE20K validation images. If the directory is missing or
empty, a deterministic synthetic fallback is returned so the harness and tests
run anywhere.
"""
from __future__ import annotations

import glob
import os
from typing import List

import torch
import torchvision.transforms as T
from PIL import Image

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _transform(img_size: int) -> T.Compose:
    return T.Compose([
        T.Resize(img_size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ])


def synthetic_images(n: int, img_size: int, seed: int = 0) -> List[torch.Tensor]:
    """Spatially-structured random images (smooth blobs) for smoke testing.

    Structured rather than i.i.d. noise so that local pooling has real signal to
    predict -- otherwise LPM is trivially ~0 for every encoder.
    """
    g = torch.Generator().manual_seed(seed)
    imgs = []
    for _ in range(n):
        low = torch.randn(3, img_size // 16, img_size // 16, generator=g)
        big = torch.nn.functional.interpolate(
            low.unsqueeze(0), size=(img_size, img_size), mode="bicubic", align_corners=False
        ).squeeze(0)
        big = (big - big.mean()) / (big.std() + 1e-6)
        imgs.append(big)
    return imgs


def load_images(image_dir: str | None, n: int, img_size: int, seed: int = 0) -> List[torch.Tensor]:
    """Load up to `n` images from `image_dir`; fall back to synthetic if absent."""
    paths: List[str] = []
    if image_dir and os.path.isdir(image_dir):
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            paths.extend(glob.glob(os.path.join(image_dir, "**", ext), recursive=True))
        paths = sorted(paths)[:n]
    if not paths:
        print(f"[data] no images at {image_dir!r}; using {n} synthetic images")
        return synthetic_images(n, img_size, seed)
    tf = _transform(img_size)
    out = []
    for p in paths:
        try:
            out.append(tf(Image.open(p).convert("RGB")))
        except Exception as e:  # noqa: BLE001
            print(f"[data] skipping {p}: {e}")
    print(f"[data] loaded {len(out)} images from {image_dir}")
    return out
