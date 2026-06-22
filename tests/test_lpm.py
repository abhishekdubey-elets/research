"""Unit tests for the LPM estimators. No downloads required.

Run: pytest -q
"""
import torch

from src.encoders import RandomPatchEncoder
from src.data import synthetic_images
from src.lpm import effective_rank, local_pool, lpm_ridge, ridge_r2


def test_local_pool_shape_and_center_exclusion():
    H, W, d = 4, 4, 5
    tokens = torch.arange(H * W * d, dtype=torch.float32).reshape(H * W, d)
    pooled = local_pool(tokens, (H, W), window=1, include_center=False)
    assert pooled.shape == (H * W, d)
    # A constant field pools back to the same constant everywhere.
    const = torch.ones(H * W, d)
    assert torch.allclose(local_pool(const, (H, W)), const)


def test_local_pool_grid_mismatch_raises():
    try:
        local_pool(torch.zeros(15, 3), (4, 4))
    except ValueError:
        return
    raise AssertionError("expected ValueError on grid mismatch")


def test_ridge_r2_perfect_linear_relation():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(500, 8, generator=g)
    W = torch.randn(8, 4, generator=g)
    Y = X @ W                                   # noiseless -> R^2 ~ 1
    assert ridge_r2(X, Y, alpha=1e-6) > 0.99


def test_ridge_r2_no_relation_is_near_zero():
    g = torch.Generator().manual_seed(1)
    X = torch.randn(500, 8, generator=g)
    Y = torch.randn(500, 4, generator=g)        # independent -> R^2 ~ 0 on held-out
    assert ridge_r2(X, Y, alpha=1e-1) < 0.2


def test_lpm_positive_when_local_beats_global():
    # Construct features where a patch is a smooth function of its neighbors but
    # only weakly tied to the global mean -> LPM should be positive.
    enc = RandomPatchEncoder(img_size=224, patch=16, dim=64)
    imgs = synthetic_images(20, 224, seed=2)
    local, glob, targ = [], [], []
    for x in imgs:
        z = enc.patch_tokens(x)
        local.append(local_pool(z, enc.grid_hw))
        glob.append(z.mean(0, keepdim=True).expand_as(z))
        targ.append(z)
    local, glob, targ = torch.cat(local), torch.cat(glob), torch.cat(targ)
    out = lpm_ridge(local, glob, targ, alpha=1e-2)
    assert out["lpm"] == out["r2_local"] - out["r2_global"]
    assert out["r2_local"] > out["r2_global"]   # smooth images -> local wins


def test_effective_rank_bounds():
    # Rank-1 data -> erank ~ 1; isotropic data -> erank ~ d.
    g = torch.Generator().manual_seed(3)
    v = torch.randn(1, 16, generator=g)
    rank1 = torch.randn(400, 1, generator=g) @ v
    assert effective_rank(rank1) < 2.0
    iso = torch.randn(2000, 16, generator=g)
    assert effective_rank(iso) > 8.0
