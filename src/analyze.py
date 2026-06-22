"""H1 test: correlate LPM with dense-transfer mIoU + bootstrap CI + decision rule.

Reads results/lpm.csv and the `miou` anchors from the config, joins on encoder
name, drops `panel.exclude` encoders, then reports Spearman rho with a
bootstrap confidence interval and prints the Week-1 decision.

Usage:
    python -m src.analyze --config configs/week1.yaml
"""
from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Tuple

import numpy as np
import yaml
from scipy import stats


def _load_lpm(path: str) -> Dict[str, dict]:
    with open(path) as f:
        return {r["encoder"]: r for r in csv.DictReader(f)}


def _join(lpm_rows: Dict[str, dict], miou: Dict[str, float], exclude: List[str],
          metric: str) -> Tuple[List[str], np.ndarray, np.ndarray]:
    names, xs, ys = [], [], []
    for name, val in miou.items():
        if name in exclude:
            continue
        if name not in lpm_rows:
            print(f"[analyze] WARN: '{name}' has mIoU but no LPM row; skipping")
            continue
        names.append(name)
        xs.append(float(lpm_rows[name][metric]))
        ys.append(float(val))
    return names, np.array(xs), np.array(ys)


def _bootstrap_spearman(x: np.ndarray, y: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    n = len(x)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(x[idx])) < 2 or len(np.unique(y[idx])) < 2:
            continue
        boots.append(stats.spearmanr(x[idx], y[idx]).statistic)
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"),) * 2
    return lo, hi


def _load_miou(config: dict) -> Dict[str, float]:
    """Manual anchors from config take precedence; else read the seg-probe CSV."""
    miou = dict(config["analysis"].get("miou") or {})
    if miou:
        return miou
    path = config["output"].get("miou_csv", "results/miou.csv")
    if os.path.exists(path):
        with open(path) as f:
            for r in csv.DictReader(f):
                miou[r["encoder"]] = float(r["miou"])
        print(f"[analyze] loaded {len(miou)} mIoU anchors from {path}")
    return miou


def run(config: dict) -> dict:
    metric = config["analysis"].get("lpm_metric", "lpm_ridge")
    lpm_rows = _load_lpm(config["output"]["lpm_csv"])
    miou = _load_miou(config)
    exclude = config["panel"].get("exclude", [])

    names, x, y = _join(lpm_rows, miou, exclude, metric)
    report = ["=== H1: corr(LPM, ADE20K mIoU) ===",
              f"metric        : {metric}",
              f"encoders (n={len(names)}): {names}",
              f"LPM           : {np.round(x, 4).tolist()}",
              f"mIoU          : {np.round(y, 3).tolist()}"]

    if len(names) < 3:
        report.append("\nINSUFFICIENT DATA: need >=3 encoders with both LPM and mIoU.")
        report.append("Fill `analysis.miou` in the config after running the linear-decoder probe.")
        _emit(config, report)
        return {"n": len(names), "rho": None}

    # Degeneracy guard: a collapsed/failed seg probe yields tied mIoU values and
    # makes any correlation an artifact. Refuse to conclude in that case.
    n_unique = len({round(v, 2) for v in y})
    n_floor = int((y <= y.min() + 1e-6).sum())
    if n_unique < 3 or n_floor >= len(y) - 1:
        report += [f"\nDEGENERATE mIoU: {n_unique} distinct values, {n_floor}/{len(y)} at the floor.",
                   "The seg probe likely failed for some encoders (e.g., constant-class head).",
                   "\nDECISION: INVALID -> fix the mIoU probe before testing H1. rho is not trustworthy."]
        _emit(config, report)
        return {"n": len(names), "rho": None, "degenerate": True}

    rho, p = stats.spearmanr(x, y)
    lo, hi = _bootstrap_spearman(x, y, config["analysis"].get("n_boot", 2000),
                                 config.get("seed", 0))
    report += [f"\nSpearman rho  : {rho:.3f}  (p={p:.3f})",
               f"95% CI (boot) : [{lo:.3f}, {hi:.3f}]"]
    if p > 0.1:
        report.append("NOTE: p > 0.1 and/or wide CI -> underpowered (small n). "
                      "Widen the panel before relying on this.")

    # Decision rule from the protocol.
    if rho >= 0.6:
        verdict = "PROCEED -> design LPM-aware method (Weeks 3-4). H1 supported."
    elif rho >= 0.4:
        verdict = ("HOLD -> add InfoNCE estimator + more encoders/layer-wise points "
                   "to raise power before committing.")
    else:
        verdict = ("PIVOT -> controlled-benchmark study; demote LPM to a secondary "
                   "finding. H1 not supported.")
    report.append(f"\nDECISION: {verdict}")
    _emit(config, report)
    return {"n": len(names), "rho": float(rho), "p": float(p), "ci": [lo, hi]}


def _emit(config: dict, lines: List[str]) -> None:
    text = "\n".join(lines)
    print(text)
    out = config["output"].get("h1_txt")
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w") as f:
            f.write(text + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        run(yaml.safe_load(f))


if __name__ == "__main__":
    main()
