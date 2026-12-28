"""
cache_hable_alignment.py — one-time per split: gold reshape evaluated at the
8 spline knots and at content-anchored points (scene top / top - 0.1 PQ),
row-aligned with comparison_cache/{split}.npz (same validity mask as
build_comparison_cache.py).

Usage:  python cache_hable_alignment.py train|val
Writes: ~/comparison_cache/{split}_gold_anchors.npz
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from build_comparison_cache_cols import FEAT_COLS, POLY_COLS
from mc_target_diagnostic_v2 import eval_gold_at_scene_values

DATA_DIR = Path.home() / "mnt" / "unplugged-rk3588" / "TrainData"
CACHE = Path.home() / "comparison_cache"
KNOT_X = np.array([round(k * 255 / 7) / 255.0 for k in range(8)], dtype=np.float32)
TOP_STEP = 0.10  # PQ step below scene top (~2x luminance at these levels)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main(split):
    path = DATA_DIR / f"{split}_dataset.csv"
    head = pd.read_csv(path, nrows=0).columns
    want = (
        FEAT_COLS
        + ["top_bar_norm", "bottom_bar_norm", "trim_2081_power", "title_key"]
        + POLY_COLS
    )
    use = [c for c in want if c in head]
    log(f"loading {len(use)} cols from {path.name}")
    df = pd.read_csv(path, usecols=use)
    log(f"  {len(df):,} rows")

    feats = [c for c in FEAT_COLS if c in df.columns]
    X = df[feats].values.astype(np.float32)
    maxscl = df["maxscl"].values.astype(np.float32)
    top = np.clip(maxscl, 0.05, 1.0)
    sub = np.clip(top - TOP_STEP, 0.02, 1.0)
    xs = np.hstack([np.tile(KNOT_X, (len(df), 1)), top[:, None], sub[:, None]]).astype(
        np.float32
    )
    log("  evaluating gold at knots + content anchors")
    g, ok = eval_gold_at_scene_values(df, xs)

    # replicate build_comparison_cache validity: gold ok at knots 6,7 & valid power & finite X
    power = df["trim_2081_power"].values.astype(np.float32)
    valid_g = (power >= 200) & (power <= 4095)
    valid = ok & valid_g & np.isfinite(X).all(axis=1)
    log(f"  valid rows: {valid.sum():,}")
    ref = np.load(CACHE / f"{split}.npz", allow_pickle=True)
    if valid.sum() != len(ref["titles"]):
        raise SystemExit(
            f"row mismatch vs {split}.npz: {valid.sum()} vs {len(ref['titles'])}"
        )
    if not np.allclose(X[valid][:, 0], ref["X"][:, 0]):
        raise SystemExit("maxscl column mismatch vs cache — alignment broken")
    np.savez_compressed(
        CACHE / f"{split}_gold_anchors.npz", gold=g[valid], xs=xs[valid]
    )
    log("  wrote gold anchors (cols: 8 knots, top, top-0.1)")


if __name__ == "__main__":
    main(sys.argv[1])
