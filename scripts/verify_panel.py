"""Validate + pre-download a panel's encoders: load each, check patch-token shape."""
import sys

import torch

sys.path.insert(0, ".")
from src.encoders import build_encoder  # noqa: E402

PANEL = [
    ("dinov2_reg_vitb14", "vit_base_patch14_reg4_dinov2.lvd142m", 14),
    ("dinov3_vitb16", "vit_base_patch16_dinov3.lvd1689m", 16),
    ("dino_vits16", "vit_small_patch16_224.dino", 16),
    ("beit_vitb16", "beit_base_patch16_224.in22k_ft_in22k", 16),
    ("eva02_vitb14", "eva02_base_patch14_224.mim_in22k", 14),
    ("clip_vitb16", "vit_base_patch16_clip_224.laion2b_ft_in1k", 16),
]

x = torch.randn(3, 224, 224)
for name, arch, p in PANEL:
    try:
        e = build_encoder({"kind": "timm", "name": name, "arch": arch, "patch": p}, img_size=224)
        z = e.patch_tokens(x)
        ok = z.shape[0] == e.grid_hw[0] * e.grid_hw[1]
        status = "OK" if ok else "GRID-MISMATCH"
        print(f"{name:20s} tokens {tuple(z.shape)} grid {e.grid_hw} {status}")
    except Exception as ex:  # noqa: BLE001
        print(f"{name:20s} FAIL: {type(ex).__name__}: {str(ex)[:90]}")
