# Empirical results log

Reproducible evidence for the negative-result paper. All CPU, frozen encoders,
ADE20K. Regenerate: `python -m src.probe/-m src.seg_probe/-m src.analyze
--config configs/week1_wide.yaml`, then the `scripts/*.py` analyses.

## Panel (n=11 learned encoders + random control)
DINOv2 S/14, B/14, B/14+reg; DINOv3 B/16; DINO S/16, B/16; MAE B/16; BEiT B/16;
EVA02 B/14; supervised B/16; CLIP B/16. (random ViT excluded — control.)

## Main result: H1 falsified
ADE20K linear-decoder mIoU (eval@112, 600 train / 200 val):

| encoder | mIoU | LPM |
|---|---|---|
| dinov3_vitb16 | 21.13 | 0.457 |
| dinov2_vitb14 | 19.95 | 0.370 |
| dinov2_vits14 | 19.84 | 0.425 |
| dinov2_reg_vitb14 | 18.79 | 0.370 |
| eva02_vitb14 | 14.87 | 0.101 |
| clip_vitb16 | 13.76 | 0.226 |
| dino_vitb16 | 12.77 | 0.420 |
| mae_vitb16 | 12.77 | 0.486 |
| dino_vits16 | 11.69 | 0.444 |
| sup_vitb16 | 11.18 | 0.199 |
| beit_vitb16 | 5.94 | 0.293 |

**Spearman(LPM, mIoU) = 0.228 (p=0.50), 95% CI [−0.50, 0.77].**

## Battery: no frozen-feature statistic predicts mIoU
Spearman vs mIoU (n=11): lpm +0.23, r2_local +0.35, r2_global +0.38, erank +0.03,
anisotropy −0.10, neigh_cos1 −0.30, neigh_cos2 −0.30, uniformity +0.16, norm_cv −0.35.
All |ρ|<0.4, all p>0.24. **Joint 9-metric leave-one-out ridge R² = −0.627** (no linear
combination beats predicting the mean).

## Robustness: the mIoU proxy is trustworthy for ranking
Encoder-ranking Spearman across probe protocols: base↔hi_res 0.991, base↔long_lo 0.973,
hi_res↔long_lo 0.982. LPM-vs-mIoU null reproduces under all three (ρ 0.16–0.25, p>0.46).

## Mechanism (the "why")
- **Low-level smoothness confound:** MAE has the *highest* LPM (0.486) but mid mIoU
  (12.8); its features are smooth/low-level (low effective rank 22) so trivially locally
  predictable — same failure mode as the random control (LPM 0.48). Local predictability
  ≠ semantic density.
- **Counterexample:** DINO and DINOv2 have near-equal LPM (~0.42) but an 8-point mIoU gap
  (12.8 vs 19.9). LPM cannot separate weak from strong dense encoders.

## Open / TODO for airtightness
- Widen panel to ~18–20 encoders (statistical power; current CIs are wide).
- Second dataset (Pascal VOC) for generality (needs seg_probe dataset generalization).
- Mechanism: formal smoothness/effective-rank analysis figure.
