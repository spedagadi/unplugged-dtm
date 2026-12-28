"""
train_xgb_highlight_model.py — Train XGBoost Highlight Roll-Off Model
=====================================================================
Predicts the optimal highlight shoulder adjustment from 88 canonical GPU features.
Target label is derived from the gold (DV-mastered) vs spline (libplacebo baseline)
curve deviation at the top two knots (indices 219, 255 in the 256-point PQ curve).

Formula:
  highlight_delta = mean(gold[knot_6], gold[knot_7]) - mean(spline_km[6], spline_km[7])

Signed scalar:
  negative → colorist crushed highlights below spline (compress shoulder)
  positive → colorist boosted highlights above spline (expand shoulder)

Exports:
  1. Pickle bundle (.pkl)
  2. Native libplacebo binary (.plxgb)
"""

import argparse
import json
import os
import pickle
import struct
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, os.path.dirname(__file__))
from dv_coef_model import (
    load_data,
    BASE_FEATURE_COLS_V2,
    SAT_FEATURE_COLS,
    SAT_FEATURE_COLS_5X5 as SAT5X5,
    SPLINE_KNOT_MAXSCL_COLS,
)
import dv_mlp_model as m

DATA_DIR = Path("F:/DTMModelData")
OUTPUT_DIR = Path(__file__).resolve().parent / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PKL = OUTPUT_DIR / "xgb_highlight_rolloff.pkl"
MODEL_PLXGB = OUTPUT_DIR / "xgb_highlight_rolloff.plxgb"
MODEL_JSON = OUTPUT_DIR / "xgb_highlight_rolloff.json"
MODEL_MANIFEST = OUTPUT_DIR / "xgb_highlight_rolloff.manifest.json"

FEAT_COLS = BASE_FEATURE_COLS_V2 + SAT_FEATURE_COLS + SAT5X5 + SPLINE_KNOT_MAXSCL_COLS
KNOT_INDICES = [round(k * 255 / 7) for k in range(8)]
HIGHLIGHT_KNOTS = [6, 7]

MAGIC = b"PLXG"
VERSION = 1


def log(msg=""):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def build_features_and_targets(split: str, clip_lo: float = -0.30, clip_hi: float = 0.60):
    path = DATA_DIR / split / f"{split}_dataset.csv"
    log(f"Loading {path.name} from {path.parent}...")
    t0 = time.time()
    df = load_data(str(path))
    log(f"  Loaded {len(df):,} rows in {time.time()-t0:.1f}s")

    log(f"  Building DVNRDataset for gold curves ...")
    ds = m.DVNRDataset(df, FEAT_COLS)
    df_valid = ds.df_valid
    N = len(df_valid)
    log(f"  {N:,} valid scenes after DVNRDataset filtering")

    feat_cols_available = [c for c in FEAT_COLS if c in df_valid.columns]
    X_base = df_valid[feat_cols_available].values.astype(np.float32)

    top_bar = (
        df_valid["top_bar_norm"].values.astype(np.float32).reshape(-1, 1)
        if "top_bar_norm" in df_valid.columns
        else np.zeros((N, 1), dtype=np.float32)
    )
    bottom_bar = (
        df_valid["bottom_bar_norm"].values.astype(np.float32).reshape(-1, 1)
        if "bottom_bar_norm" in df_valid.columns
        else np.zeros((N, 1), dtype=np.float32)
    )

    maxscl_col = df_valid["maxscl"].values.astype(np.float32)
    comp_strength = (0.5444 / np.clip(maxscl_col, 1e-6, None)).astype(np.float32).reshape(-1, 1)

    X = np.hstack([X_base, top_bar, bottom_bar, comp_strength])
    feat_names = feat_cols_available + ["top_bar_norm", "bottom_bar_norm", "_compression_strength"]

    if len(feat_names) != 88:
        raise ValueError(f"Expected exactly 88 features, got {len(feat_names)}: {feat_names}")

    gold_curves = ds.curves
    spline_km_cols = [f"spline_km_{i}" for i in range(8)]
    spline_knots = df_valid[spline_km_cols].values.astype(np.float32)

    gold_at_hi = gold_curves[:, [KNOT_INDICES[k] for k in HIGHLIGHT_KNOTS]]
    spline_at_hi = spline_knots[:, HIGHLIGHT_KNOTS]

    y_raw = (gold_at_hi - spline_at_hi).mean(axis=1).astype(np.float32)

    pcts_raw = np.percentile(y_raw, [1, 5, 25, 50, 75, 95, 99])
    log(f"  Pre-clip target for {split}:")
    log(f"    range=[{y_raw.min():.4f}, {y_raw.max():.4f}]  mean={y_raw.mean():.4f}  std={y_raw.std():.4f}")
    log(f"    p1={pcts_raw[0]:+.4f}  p5={pcts_raw[1]:+.4f}  p25={pcts_raw[2]:+.4f}  "
        f"p50={pcts_raw[3]:+.4f}  p75={pcts_raw[4]:+.4f}  p95={pcts_raw[5]:+.4f}  p99={pcts_raw[6]:+.4f}")
    clipped_lo = (y_raw < clip_lo).sum()
    clipped_hi = (y_raw > clip_hi).sum()
    log(f"    clipped below {clip_lo}: {clipped_lo:,} ({clipped_lo/N*100:.1f}%)  "
        f"clipped above {clip_hi}: {clipped_hi:,} ({clipped_hi/N*100:.1f}%)")

    y = np.clip(y_raw, clip_lo, clip_hi)

    crush = (y < -0.02).sum()
    neutral = (np.abs(y) <= 0.02).sum()
    boost = (y > 0.02).sum()
    pcts = np.percentile(y, [5, 25, 50, 75, 95])

    log(f"  Post-clip target (clip=[{clip_lo}, {clip_hi}]):")
    log(f"    range=[{y.min():.4f}, {y.max():.4f}]  mean={y.mean():.4f}  std={y.std():.4f}")
    log(f"    crush={crush:,} ({crush/N*100:.1f}%)  neutral={neutral:,} ({neutral/N*100:.1f}%)  "
        f"boost={boost:,} ({boost/N*100:.1f}%)")
    log(f"    p5={pcts[0]:+.4f}  p25={pcts[1]:+.4f}  p50={pcts[2]:+.4f}  "
        f"p75={pcts[3]:+.4f}  p95={pcts[4]:+.4f}")

    # Per-title breakdown if available
    title_col = None
    for col in ("title", "series", "show", "source"):
        if col in df_valid.columns:
            title_col = col
            break
    if title_col:
        log(f"\n  Per-title highlight delta (sorted by |mean|):")
        log(f"  {'Title':<25s} {'N':>7s} {'mean':>8s} {'std':>7s} {'crush%':>7s} {'boost%':>7s}")
        log(f"  {'-'*25} {'-'*7} {'-'*8} {'-'*7} {'-'*7} {'-'*7}")
        titles = df_valid[title_col].values
        rows = []
        for t in sorted(set(titles)):
            mask = titles == t
            yt = y[mask]
            rows.append((str(t)[:24], mask.sum(), yt.mean(), yt.std(),
                         (yt < -0.02).mean() * 100, (yt > 0.02).mean() * 100))
        rows.sort(key=lambda r: -abs(r[2]))
        for name, n, mn, sd, cr_pct, bo_pct in rows:
            log(f"  {name:<25s} {n:>7,d} {mn:>+8.4f} {sd:>7.4f} {cr_pct:>6.1f}% {bo_pct:>6.1f}%")

    return X, y, feat_names


def export_native_plxgb(model, feat_names, train_mae, val_mae, corr,
                         out_plxgb_path, out_manifest_path,
                         clip_lo=-0.30, clip_hi=0.60):
    booster = model.get_booster()
    booster_json = json.loads(booster.save_raw(raw_format="json").decode("utf-8"))
    learner = booster_json["learner"]
    tree_model = learner["gradient_booster"]["model"]
    trees = tree_model["trees"]
    learner_params = learner["learner_model_param"]
    raw_base_score = str(learner_params["base_score"]).strip("[] \t\r\n")
    base_score = float(raw_base_score)
    learning_rate = float(model.get_params().get("learning_rate") or 0.05)

    with open(out_plxgb_path, "wb") as out:
        out.write(struct.pack("<4sIIIIff", MAGIC, VERSION, len(feat_names),
                              len(trees), 0, base_score, learning_rate))
        for tree in trees:
            left = tree["left_children"]
            out.write(struct.pack("<I", len(left)))
            for i in range(len(left)):
                out.write(struct.pack(
                    "<iiifBB", int(left[i]), int(tree["right_children"][i]),
                    int(tree["split_indices"][i]), float(tree["split_conditions"][i]),
                    int(tree["default_left"][i]), int(tree["split_type"][i])))
            out.write(struct.pack("<" + "f" * len(tree["base_weights"]),
                                  *(float(value) for value in tree["base_weights"])))

    manifest = {
        "format": "libplacebo-xgboost-binary",
        "version": VERSION,
        "schema": "libplacebo-ml-highlight-v1",
        "feature_count": len(feat_names),
        "feature_names": feat_names,
        "output": "highlight_rolloff",
        "tree_count": len(trees),
        "base_score": base_score,
        "learning_rate": learning_rate,
        "clip": {"minimum": clip_lo, "maximum": clip_hi},
        "training": {
            "mode": "highlight_rolloff_delta",
            "target_knots": list(HIGHLIGHT_KNOTS),
            "target_pq_indices": [KNOT_INDICES[k] for k in HIGHLIGHT_KNOTS],
            "train_mae": float(train_mae),
            "val_mae": float(val_mae),
            "corr": float(corr),
        },
    }
    with open(out_manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    log(f"Native binary exported: {out_plxgb_path} ({os.path.getsize(out_plxgb_path):,} bytes)")
    log(f"Manifest exported:      {out_manifest_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=600)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--clip-lo", type=float, default=-0.30,
                        help="Lower clip for target (default: -0.30)")
    parser.add_argument("--clip-hi", type=float, default=0.50,
                        help="Upper clip for target (default: 0.50, data caps at ~0.469)")
    args = parser.parse_args()

    log("=" * 70)
    log("ZION CORE HIGHLIGHT ROLL-OFF MODEL TRAINING")
    log(f"Config: n_estimators={args.n_estimators}, max_depth={args.max_depth}, lr={args.lr}")
    log(f"Target: mean delta at knots {HIGHLIGHT_KNOTS} "
        f"(PQ indices {[KNOT_INDICES[k] for k in HIGHLIGHT_KNOTS]})")
    log(f"Clip range: [{args.clip_lo}, {args.clip_hi}]")
    log("=" * 70)

    X_train, y_train, feat_names = build_features_and_targets("train", args.clip_lo, args.clip_hi)
    X_val, y_val, _ = build_features_and_targets("val", args.clip_lo, args.clip_hi)

    log(f"\nTraining set shape:   {X_train.shape}")
    log(f"Validation set shape: {X_val.shape}")

    device = "cuda"
    try:
        test_xgb = xgb.XGBRegressor(n_estimators=1, device="cuda")
        test_xgb.fit(X_train[:10], y_train[:10])
        log("GPU acceleration (CUDA) confirmed.")
    except Exception as e:
        log(f"CUDA initialization fell back to CPU: {e}")
        device = "cpu"

    model = xgb.XGBRegressor(
        tree_method="hist",
        device=device,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.lr,
        subsample=0.85,
        colsample_bytree=0.80,
        objective="reg:squarederror",
        random_state=42,
    )

    log("\nStarting model training...")
    t0 = time.time()
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=100,
    )
    elapsed = time.time() - t0
    log(f"Training completed in {elapsed:.1f}s")

    y_pred_train = model.predict(X_train).astype(np.float32)
    y_pred_val = model.predict(X_val).astype(np.float32)

    train_mae = float(np.abs(y_pred_train - y_train).mean())
    val_mae = float(np.abs(y_pred_val - y_val).mean())
    corr = float(np.corrcoef(y_pred_val, y_val)[0, 1])

    log("\n" + "=" * 70)
    log("HIGHLIGHT ROLL-OFF MODEL RESULTS")
    log("=" * 70)
    log(f"Train MAE:              {train_mae:.5f}")
    log(f"Validation MAE:         {val_mae:.5f}")
    log(f"Validation Correlation: {corr:.4f}")
    log(f"Predicted Val Range:    [{y_pred_val.min():.4f}, {y_pred_val.max():.4f}]")
    log(f"Predicted Val Mean:     {y_pred_val.mean():.4f} (target mean: {y_val.mean():.4f})")

    # Direction accuracy: does the model get crush-vs-boost right?
    pred_dir = np.sign(np.where(np.abs(y_pred_val) < 0.005, 0, y_pred_val))
    true_dir = np.sign(np.where(np.abs(y_val) < 0.005, 0, y_val))
    nontrivial = true_dir != 0
    if nontrivial.sum() > 0:
        dir_acc = (pred_dir[nontrivial] == true_dir[nontrivial]).mean()
        log(f"Direction accuracy:     {dir_acc*100:.1f}% (crush vs boost, excl. near-zero)")

    crush_mask = y_val < -0.02
    boost_mask = y_val > 0.02
    neutral_mask = np.abs(y_val) <= 0.02
    if crush_mask.sum() > 0:
        log(f"  Crush MAE:  {np.abs(y_pred_val[crush_mask] - y_val[crush_mask]).mean():.5f} "
            f"(n={crush_mask.sum():,})")
    if boost_mask.sum() > 0:
        log(f"  Boost MAE:  {np.abs(y_pred_val[boost_mask] - y_val[boost_mask]).mean():.5f} "
            f"(n={boost_mask.sum():,})")
    if neutral_mask.sum() > 0:
        log(f"  Neutral MAE: {np.abs(y_pred_val[neutral_mask] - y_val[neutral_mask]).mean():.5f} "
            f"(n={neutral_mask.sum():,})")

    # Spline baseline comparison (spline predicts delta=0 by definition)
    spline_mae = float(np.abs(y_val).mean())
    improvement = (1 - val_mae / spline_mae) * 100
    log(f"\n  Spline baseline MAE:  {spline_mae:.5f} (predicts delta=0)")
    log(f"  Model improvement:    {improvement:+.1f}% over spline")

    importances = model.feature_importances_
    top_indices = np.argsort(importances)[-15:][::-1]
    log("\nTop 15 Feature Importances:")
    for idx in top_indices:
        log(f"  {feat_names[idx]:35s} = {importances[idx]:.5f}")

    log(f"\nSaving pickle model to {MODEL_PKL}...")
    with open(MODEL_PKL, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "feat_cols": feat_names,
                "mode": "highlight_rolloff_delta",
                "target_knots": list(HIGHLIGHT_KNOTS),
                "train_mae": train_mae,
                "val_mae": val_mae,
                "corr": corr,
            },
            f,
        )

    model.save_model(str(MODEL_JSON))
    log(f"Saved XGBoost JSON to {MODEL_JSON}")

    export_native_plxgb(
        model,
        feat_names,
        train_mae,
        val_mae,
        corr,
        MODEL_PLXGB,
        MODEL_MANIFEST,
        clip_lo=args.clip_lo,
        clip_hi=args.clip_hi,
    )

    repo_plxgb = Path(__file__).resolve().parent.parent / "xgb_highlight_rolloff.plxgb"
    with open(MODEL_PLXGB, "rb") as src_f, open(repo_plxgb, "wb") as dst_f:
        dst_f.write(src_f.read())
    log(f"Copied to repo binary: {repo_plxgb}")


if __name__ == "__main__":
    main()
