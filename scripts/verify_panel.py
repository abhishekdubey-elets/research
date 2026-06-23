"""Validate + pre-download every encoder in a config's panel.

Loads each encoder and checks the patch-token count matches its grid. Catches
bad tags / arch mismatches (e.g. SAM ViT) BEFORE a multi-hour run wastes time.

Usage: python scripts/verify_panel.py [config.yaml]   (default: week1_wide.yaml)
"""
import sys

import torch
import yaml

sys.path.insert(0, ".")
from src.encoders import build_encoder  # noqa: E402

cfg_path = sys.argv[1] if len(sys.argv) > 1 else "configs/week1_wide.yaml"
cfg = yaml.safe_load(open(cfg_path))
img_size = cfg["data"]["img_size"]
x = torch.randn(3, img_size, img_size)

ok, bad = 0, 0
for spec in cfg["panel"]["encoders"]:
    name = spec["name"]
    try:
        e = build_encoder(spec, img_size=img_size)
        z = e.patch_tokens(x)
        match = z.shape[0] == e.grid_hw[0] * e.grid_hw[1]
        print(f"{name:24s} tokens {tuple(z.shape)} grid {e.grid_hw} "
              f"{'OK' if match else 'GRID-MISMATCH'}")
        ok += 1 if match else 0
        bad += 0 if match else 1
    except Exception as ex:  # noqa: BLE001
        print(f"{name:24s} FAIL: {type(ex).__name__}: {str(ex)[:80]}")
        bad += 1

print(f"\n{ok} ok, {bad} problematic")
