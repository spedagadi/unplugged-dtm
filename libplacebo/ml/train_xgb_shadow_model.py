"""
train_xgb_shadow_model.py — Train XGBoost Shadow Recovery & Toe-Lift Model
========================================================================
Predicts the optimal shadow recovery toe-lift parameter from 88 canonical GPU features.
Target label is derived directly from Dolby Vision Level 2 metadata:
  - trim_2081_offset (colorist black pedestal lift delta)
  - shadow_dev (precomputed native tone-map shadow crush compensation)

Formula:
  lift_delta = max(0, trim_2081_offset - 2048) / (2269 - 2048)
  shadow_crush = max(0, -shadow_dev) / 0.10
  target_shadow_toe_lift = (lift_delta * 0.60 + shadow_crush * 0.40) * 0.40

Exports:
  1. Pickle bundle (.pkl)
  2. Native libplacebo binary (.plxgb) via export_gamma_model_native.py logic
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
    BASE_FEATURE_COLS_V2,
    SAT_FEATURE_COLS,
    SAT_FEATURE_COLS_5X5 as SAT5X5,
    SPLINE_KNOT_MAXSCL_COLS,
)

DATA_DIR = Path("F:/DTMModelData")
OUTPUT_DIR = Path(__file__).resolve().parent / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PKL = OUTPUT_DIR / "xgb_shadow_recovery.pkl"
MODEL_PLXGB = OUTPUT_DIR / "xgb_shadow_recovery.plxgb"
MODEL_JSON = OUTPUT_DIR / "xgb_shadow_recovery.json"
MODEL_MANIFEST = OUTPUT_DIR / "xgb_shadow_recovery.manifest.json"

FEAT_COLS = BASE_FEATURE_COLS_V2 + SAT_FEATURE_COLS + SAT5X5 + SPLINE_KNOT_MAXSCL_COLS

MAGIC = b"PLXG"
VERSION = 1


def log(msg=""):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def build_features_and_targets(split: str):
    path = DATA_DIR / split / f"{split}_dataset.csv"
    log(f"Loading {path.name} from {path.parent}...")
    t0 = time.time()
    df = pd.read_csv(str(path))
    log(f"  Loaded {len(df):,} rows in {time.time()-t0:.1f}s")

    # 1. 85 base features
    feat_cols_available = [c for c in FEAT_COLS if c in df.columns]
    X_base = df[feat_cols_available].values.astype(np.float32)

    # 2. Geometry features: top_bar_norm (85), bottom_bar_norm (86)
    top_bar = (
        df["top_bar_norm"].values.astype(np.float32).reshape(-1, 1)
        if "top_bar_norm" in df.columns
        else np.zeros((len(df), 1), dtype=np.float32)
    )
    bottom_bar = (
        df["bottom_bar_norm"].values.astype(np.float32).reshape(-1, 1)
        if "bottom_bar_norm" in df.columns
        else np.zeros((len(df), 1), dtype=np.float32)
    )

    # 3. Compression strength: features[87] = 0.5444 / max(maxscl, 1e-6)
    maxscl_col = df["maxscl"].values.astype(np.float32)
    comp_strength = (0.5444 / np.clip(maxscl_col, 1e-6, None)).astype(np.float32).reshape(-1, 1)

    X = np.hstack([X_base, top_bar, bottom_bar, comp_strength])
    feat_names = feat_cols_available + ["top_bar_norm", "bottom_bar_norm", "_compression_strength"]

    if len(feat_names) != 88:
        raise ValueError(f"Expected exactly 88 features, got {len(feat_names)}: {feat_names}")

    # 4. Target label: target_shadow_toe_lift in [0.0, 0.40]
    raw_offset = df["trim_2081_offset"].fillna(2048.0).values.astype(np.float32)
    shadow_dev = df["shadow_dev"].fillna(0.0).values.astype(np.float32)

    lift_delta = np.maximum(0.0, raw_offset - 2048.0) / (2269.0 - 2048.0)  # [0.0, 1.0]
    shadow_crush = np.maximum(0.0, -shadow_dev) / 0.10                      # [0.0, 1.0+]
    shadow_crush = np.clip(shadow_crush, 0.0, 1.0)

    y = (lift_delta * 0.60 + shadow_crush * 0.40) * 0.40
    y = np.clip(y, 0.0, 0.40).astype(np.float32)

    log(f"  Target summary for {split}: min={y.min():.4f}, max={y.max():.4f}, mean={y.mean():.4f}, std={y.std():.4f}")
    log(f"  Non-zero target fraction: {(y > 0.005).mean()*100:.1f}%")

    return X, y, feat_names


def export_native_plxgb(model, feat_names, train_mae, val_mae, corr, out_plxgb_path, out_manifest_path):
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
        "schema": "libplacebo-ml-shadow-v1",
        "feature_count": len(feat_names),
        "feature_names": feat_names,
        "output": "shadow_toe_lift",
        "tree_count": len(trees),
        "base_score": base_score,
        "learning_rate": learning_rate,
        "clip": {"minimum": 0.0, "maximum": 0.40},
        "training": {
            "mode": "target_shadow_toe_lift",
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
    args = parser.parse_args()

    log("=" * 70)
    log("ZION CORE SHADOW RECOVERY MODEL TRAINING")
    log(f"Config: n_estimators={args.n_estimators}, max_depth={args.max_depth}, lr={args.lr}")
    log("=" * 70)

    X_train, y_train, feat_names = build_features_and_targets("train")
    X_val, y_val, _ = build_features_and_targets("val")

    log(f"\nTraining set shape:   {X_train.shape}")
    log(f"Validation set shape: {X_val.shape}")

    # Check CUDA availability for xgboost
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

    # Evaluation
    y_pred_train = model.predict(X_train).astype(np.float32)
    y_pred_val = model.predict(X_val).astype(np.float32)

    train_mae = float(np.abs(y_pred_train - y_train).mean())
    val_mae = float(np.abs(y_pred_val - y_val).mean())
    corr = float(np.corrcoef(y_pred_val, y_val)[0, 1])

    log("\n" + "=" * 70)
    log(f"Validation MAE:         {val_mae:.5f} (target scale [0.0, 0.40])")
    log(f"Validation Correlation: {corr:.4f}")
    log(f"Predicted Val Range:    [{y_pred_val.min():.4f}, {y_pred_val.max():.4f}]")
    log(f"Predicted Val Mean:     {y_pred_val.mean():.4f} (target mean: {y_val.mean():.4f})")
    log("=" * 70)

    # Top features
    importances = model.feature_importances_
    top_indices = np.argsort(importances)[-15:][::-1]
    log("\nTop 15 Feature Importances:")
    for idx in top_indices:
        log(f"  {feat_names[idx]:35s} = {importances[idx]:.5f}")

    # 1. Save pickle bundle
    log(f"\nSaving pickle model to {MODEL_PKL}...")
    with open(MODEL_PKL, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "feat_cols": feat_names,
                "mode": "target_shadow_toe_lift",
                "train_mae": train_mae,
                "val_mae": val_mae,
                "corr": corr,
            },
            f,
        )

    # 2. Save JSON model
    model.save_model(str(MODEL_JSON))
    log(f"Saved XGBoost JSON to {MODEL_JSON}")

    # 3. Export native .plxgb binary
    export_native_plxgb(
        model,
        feat_names,
        train_mae,
        val_mae,
        corr,
        MODEL_PLXGB,
        MODEL_MANIFEST,
    )

    # Copy to libplacebo repo root as well so default loader finds it
    repo_plxgb = Path(__file__).resolve().parent.parent / "xgb_shadow_recovery.plxgb"
    with open(MODEL_PLXGB, "rb") as src_f, open(repo_plxgb, "wb") as dst_f:
        dst_f.write(src_f.read())
    log(f"Copied to repo binary: {repo_plxgb}")


if __name__ == "__main__":
    main()
