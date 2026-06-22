# jepa-dense-lpm

Week-1 diagnostic harness for the project **"What actually makes JEPA features dense?"**

We test one falsifiable hypothesis before designing any new method:

> **H1.** Across frozen pretrained vision encoders, the **Local Prediction Margin (LPM)** —
> how much more a patch embedding is determined by its *local neighborhood* than by the
> *global image summary* — positively correlates with frozen-feature dense-transfer quality
> (ADE20K linear-decoder mIoU).

If H1 holds (Spearman rho >= 0.6), LPM unifies the heuristics used by DMT-JEPA,
Dense-JEPA, and V-JEPA-2.1 (all inject local supervision => all raise LPM's local term),
and motivates an LPM-aware masking method (Weeks 3-4). If H1 fails, we pivot to a
controlled-benchmark study and demote LPM to a secondary finding.

## The metric

For a frozen encoder f, image x -> patch tokens z_i in R^d:

    LPM(f) = I(z_i ; z_{N(i)})  -  I(z_i ; z_global)
             \_____local_______/    \____global______/

- `z_{N(i)}` : mean of the local spatial neighborhood of patch i (window k).
- `z_global` : mean-pooled (gist) token of the image.

Two estimators (run both; agreement = robustness):
1. **Ridge-R^2** (`src/lpm.py:lpm_ridge`) - deterministic, cheap, primary screen.
2. **InfoNCE margin** (`src/lpm.py:lpm_infonce`) - MI lower bound; the *difference* form
   cancels much of the standard InfoNCE bias, preempting the obvious reviewer attack.

A **spatial effective-rank** guard (`src/lpm.py:effective_rank`) flags degenerate/collapsed
encoders so a near-zero LPM is interpreted correctly.

> CAVEAT (important for review): LPM measures local *predictability*, not semantic quality.
> A random linear projection of raw pixels has high local predictability but poor semantics.
> Restrict the H1 panel to *learned* encoders; the `random_vit` encoder is a smoke-test
> control only and is excluded from H1 by `panel.exclude` in the config.

## Quickstart

```bash
pip install -r requirements.txt

# 0. Smoke test: runs with NO downloads (random encoder + synthetic images)
pytest -q

# 1. Compute LPM for the encoder panel -> results/lpm.csv
python -m src.probe --config configs/week1.yaml

# 2. Linear-decoder ADE20K mIoU anchors -> results/miou.csv
python -m src.seg_probe --config configs/week1.yaml

# 3. Test H1 (joins lpm.csv + miou.csv) -> results/h1.txt
python -m src.analyze --config configs/week1.yaml
```

Steps 1-2 fall back to synthetic data when the real datasets are absent, so the
whole pipeline runs end-to-end with no downloads (numbers are then meaningless --
smoke test only). For real anchors, set `data.image_dir` and `seg_probe.ade20k_root`.

## Layout

    configs/week1.yaml   panel, data paths, estimator hyperparameters, decision rule
    src/lpm.py           LPM estimators + effective rank + local pooling
    src/encoders.py      frozen-encoder registry (DINOv2/v3, I-JEPA, V-JEPA2, random)
    src/data.py          ADE20K-val image loading (images only for Wk1) + synthetic fallback
    src/probe.py         runner: per-encoder LPM -> CSV
    src/analyze.py       H1 correlation test + bootstrap CIs + decision rule
    tests/test_lpm.py    unit tests (no downloads required)

## Status

Week 1. Encoder weight loaders for I-JEPA / V-JEPA2 require local checkpoint paths
(see `src/encoders.py` docstrings); DINOv2/v3 load via `torch.hub`. DMT-JEPA weights
unconfirmed as of this writing - add to the panel only if a public checkpoint is found.
