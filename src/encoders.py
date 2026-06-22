"""Frozen-encoder registry.

Every encoder exposes a uniform interface:

    enc.name              -> str
    enc.grid_hw           -> (H, W) patch grid for the configured image size
    enc.patch_tokens(x)   -> [N, d] patch tokens for ONE image tensor x [3, H, W]
                             (CLS / register tokens dropped), no grad.

The `random_vit` encoder runs anywhere with NO downloads and is used for smoke
tests. Real encoders (DINOv2/v3 via torch.hub, I-JEPA / V-JEPA2 via local
checkpoints) are loaded lazily so importing this module never hits the network.

NOTE: `random_vit` is a CONTROL ONLY. A random projection of raw patches retains
strong local pixel structure (high LPM) yet has no semantics (low mIoU); keeping
it in the H1 panel would inject an outlier. Exclude it via `panel.exclude`.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder:
    name: str = "base"
    grid_hw: Tuple[int, int] = (14, 14)

    @torch.no_grad()
    def patch_tokens(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Random control encoder (no downloads)
# --------------------------------------------------------------------------- #
class RandomPatchEncoder(Encoder):
    """Deterministic random linear projection of flattened patches.

    Control baseline only -- NOT a learned encoder. See module docstring.
    """

    def __init__(self, img_size: int = 224, patch: int = 16, dim: int = 384,
                 seed: int = 0, name: str = "random_vit"):
        self.name = name
        self.patch = patch
        g = torch.Generator().manual_seed(seed)
        self.proj = torch.randn(3 * patch * patch, dim, generator=g) / (patch * 3) ** 0.5
        self.grid_hw = (img_size // patch, img_size // patch)

    @torch.no_grad()
    def patch_tokens(self, x: torch.Tensor) -> torch.Tensor:
        p = self.patch
        patches = (
            x.unfold(1, p, p).unfold(2, p, p)        # [3, H/p, W/p, p, p]
            .permute(1, 2, 0, 3, 4).reshape(-1, 3 * p * p)
        )
        return patches @ self.proj.to(x.dtype)


# --------------------------------------------------------------------------- #
# DINOv2 / DINOv3 via torch.hub (the "healthy dense" anchors)
# --------------------------------------------------------------------------- #
class HubViTEncoder(Encoder):
    """DINOv2/v3 ViT loaded from torch.hub; uses get_intermediate_layers."""

    def __init__(self, name: str, repo: str, entry: str, img_size: int = 224, patch: int = 14):
        self.name = name
        self.model = torch.hub.load(repo, entry).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.grid_hw = (img_size // patch, img_size // patch)

    @torch.no_grad()
    def patch_tokens(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.model.get_intermediate_layers(x.unsqueeze(0), n=1)[0]  # [1, N, d]
        return feats.squeeze(0)


# --------------------------------------------------------------------------- #
# timm-backed ViT (I-JEPA architecture proxy; loads a local state_dict)
# --------------------------------------------------------------------------- #
class TimmViTEncoder(Encoder):
    """A timm ViT used as a frozen feature extractor.

    For I-JEPA: I-JEPA's target/context encoder is a standard ViT, so we
    instantiate the matching timm arch and load the I-JEPA checkpoint's encoder
    weights via `ckpt_path`. Map the state_dict keys in `_load_ijepa` as needed
    for the specific release.
    """

    def __init__(self, name: str, arch: str = "vit_base_patch16_224",
                 ckpt_path: str | None = None, img_size: int = 224, patch: int = 16):
        import timm  # local import: only needed for real runs
        self.name = name
        # Load timm's PRETRAINED weights unless we're overriding with a local
        # checkpoint (e.g. I-JEPA). pretrained=False would give random weights.
        pretrained = ckpt_path is None
        try:
            # img_size kwarg lets models with a non-224 default (e.g. DINOv2=518)
            # interpolate positional embeddings to our resolution.
            self.model = timm.create_model(arch, pretrained=pretrained,
                                           num_classes=0, img_size=img_size).eval()
        except TypeError:
            self.model = timm.create_model(arch, pretrained=pretrained,
                                           num_classes=0).eval()
        if ckpt_path:
            self._load_ijepa(ckpt_path)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.grid_hw = (img_size // patch, img_size // patch)

    def _load_ijepa(self, ckpt_path: str) -> None:
        sd = torch.load(ckpt_path, map_location="cpu")
        sd = sd.get("target_encoder", sd.get("encoder", sd))
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        print(f"[{self.name}] loaded checkpoint "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")

    @torch.no_grad()
    def patch_tokens(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.model.forward_features(x.unsqueeze(0))  # [1, 1+N, d] or [1, N, d]
        feats = feats.squeeze(0)
        n = self.grid_hw[0] * self.grid_hw[1]
        return feats[-n:]  # drop leading CLS/register tokens, keep N patches


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
_HUB = {
    "dinov2_vits14": ("facebookresearch/dinov2", "dinov2_vits14", 14),
    "dinov2_vitb14": ("facebookresearch/dinov2", "dinov2_vitb14", 14),
}


def build_encoder(spec: dict, img_size: int = 224) -> Encoder:
    """Construct an encoder from a config entry.

    spec keys: kind (random|hub|timm), name, plus kind-specific fields.
    """
    kind = spec["kind"]
    if kind == "random":
        return RandomPatchEncoder(img_size=img_size, dim=spec.get("dim", 384),
                                  patch=spec.get("patch", 16), seed=spec.get("seed", 0),
                                  name=spec.get("name", "random_vit"))
    if kind == "hub":
        if spec["name"] in _HUB:
            repo, entry, patch = _HUB[spec["name"]]
        else:
            repo, entry, patch = spec["repo"], spec["entry"], spec.get("patch", 14)
        return HubViTEncoder(spec["name"], repo, entry, img_size, patch)
    if kind == "timm":
        return TimmViTEncoder(spec["name"], spec.get("arch", "vit_base_patch16_224"),
                              spec.get("ckpt_path"), img_size, spec.get("patch", 16))
    raise ValueError(f"unknown encoder kind: {kind}")
