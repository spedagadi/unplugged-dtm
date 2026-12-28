"""
train_xgb_l2_power.py — Per-scene L2 gamma predictor
=====================================================
Predicts gamma = 2048 / power from 88 canonical GPU features.

    gamma > 1.0 = more contrast (DV colorist boosted midtone S-curve)
    gamma = 1.0 = neutral (no change)
    gamma < 1.0 = less contrast (rare)

Inference: apply predicted gamma via region-protected pow() in the L2 shader.
    power=1575 → gamma=1.30 (typical dark drama)
    power=2048 → gamma=1.00 (no change)

Exports:
  1. Pickle bundle (.pkl)
  2. Native libplacebo binary (.plxgb)

Usage:
    python ml/train_xgb_l2_power.py
"""

import argparse, json, os, pickle, struct, sys, time
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from dv_coef_model import (load_data, BASE_FEATURE_COLS_V2, SAT_FEATURE_COLS,
                            SPLINE_KNOT_MAXSCL_COLS, SAT_FEATURE_COLS_5X5 as SAT5X5)

DATA_DIR   = Path("F:/DTMModelData")
OUTPUT_DIR = Path(__file__).resolve().parent / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PKL      = OUTPUT_DIR / "xgb_gamma_model.pkl"
MODEL_PLXGB    = OUTPUT_DIR / "xgb_gamma_model.plxgb"
MODEL_JSON     = OUTPUT_DIR / "xgb_gamma_model.json"
MODEL_MANIFEST = OUTPUT_DIR / "xgb_gamma_model.manifest.json"
LOG_PATH       = DATA_DIR / "xgb_l2_power_train.log"

FEAT_COLS = BASE_FEATURE_COLS_V2 + SAT_FEATURE_COLS + SAT5X5 + SPLINE_KNOT_MAXSCL_COLS

MAGIC = b"PLXG"
VERSION = 1

log_fh = None
def log(msg=""):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if log_fh:
        log_fh.write(line + "\n"); log_fh.flush()


def build_features_and_targets(split: str):
    path = DATA_DIR / split / f"{split}_dataset.csv"
    log(f"Loading {path.name}...")
    t0 = time.time()
    df = pd.read_csv(str(path))
    N = len(df)
    log(f"  {N:,} rows  ({time.time()-t0:.1f}s)")

    feat_cols_available = [c for c in FEAT_COLS if c in df.columns]
    X_base = df[feat_cols_available].values.astype(np.float32)

    top_bar = (
        df["top_bar_norm"].values.astype(np.float32).reshape(-1, 1)
        if "top_bar_norm" in df.columns
        else np.zeros((N, 1), dtype=np.float32)
    )
    bottom_bar = (
        df["bottom_bar_norm"].values.astype(np.float32).reshape(-1, 1)
        if "bottom_bar_norm" in df.columns
        else np.zeros((N, 1), dtype=np.float32)
    )

    maxscl_col = df["maxscl"].values.astype(np.float32)
    comp_strength = (0.5444 / np.clip(maxscl_col, 1e-6, None)).astype(np.float32).reshape(-1, 1)

    X = np.hstack([X_base, top_bar, bottom_bar, comp_strength])
    feat_names = feat_cols_available + ["top_bar_norm", "bottom_bar_norm", "_compression_strength"]

    if len(feat_names) != 88:
        raise ValueError(f"Expected exactly 88 features, got {len(feat_names)}: {feat_names}")

    target_col = "trim_2081_power"
    if target_col not in df.columns:
        log(f"  ERROR: {target_col} not in CSV!")
        return None, None, None

    power = df[target_col].values.astype(np.float32)

    valid_mask = (power >= 200) & (power <= 4095)
    X = X[valid_mask]
    power = power[valid_mask]

    y = 2048.0 / power
    y = np.clip(y, 0.5, 1.5).astype(np.float32)

    log(f"  X shape: {X.shape}  (dropped {(~valid_mask).sum()} invalid rows)")
    log(f"  gamma target: mean={y.mean():.3f}  std={y.std():.3f}  "
        f"range=[{y.min():.3f}, {y.max():.3f}]")
    log(f"  power equivalent: mean={2048/y.mean():.0f}  "
        f"range=[{2048/y.max():.0f}, {2048/y.min():.0f}]")

    return X, y, feat_names


def export_native_plxgb(model, feat_names, train_mae, val_mae, corr,
                         out_plxgb_path, out_manifest_path):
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
        "schema": "libplacebo-ml-gamma-v1",
        "feature_count": len(feat_names),
        "feature_names": feat_names,
        "output": "gamma",
        "tree_count": len(trees),
        "base_score": base_score,
        "learning_rate": learning_rate,
        "clip": {"minimum": 0.5, "maximum": 1.5},
        "training": {
            "mode": "gamma",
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-estimators", type=int, default=500)
    ap.add_argument("--max-depth",    type=int, default=6)
    ap.add_argument("--lr",           type=float, default=0.05)
    args = ap.parse_args()

    global log_fh
    log_fh = open(LOG_PATH, "w", buffering=1, encoding="utf-8")
    log("=" * 70)
    log("ZION CORE GAMMA (L2 POWER) MODEL TRAINING")
    log(f"Config: n_est={args.n_estimators}  depth={args.max_depth}  lr={args.lr}")
    log("=" * 70)

    X_train, y_train, feat_names = build_features_and_targets("train")
    X_val,   y_val,   _          = build_features_and_targets("val")

    if X_train is None:
        log("ABORT: missing target column"); return

    log(f"\nTrain: {X_train.shape}  Val: {X_val.shape}")

    from xgboost import XGBRegressor

    model = XGBRegressor(
        n_estimators     = args.n_estimators,
        max_depth        = args.max_depth,
        learning_rate    = args.lr,
        subsample        = 0.85,
        colsample_bytree = 0.80,
        tree_method      = "hist",
        device           = "cuda",
        objective        = "reg:squarederror",
        random_state     = 42,
    )

    log(f"\nTraining...")
    t0 = time.time()
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=100,
    )
    log(f"Training complete: {time.time()-t0:.1f}s")

    y_pred_train = model.predict(X_train).astype(np.float32)
    y_pred_val = model.predict(X_val).astype(np.float32)

    train_mae = float(np.abs(y_pred_train - y_train).mean())
    val_mae = float(np.abs(y_pred_val - y_val).mean())
    corr = float(np.corrcoef(y_pred_val, y_val)[0, 1])

    log(f"\n{'='*70}")
    log(f"GAMMA MODEL RESULTS")
    log(f"{'='*70}")
    log(f"Train MAE:              {train_mae:.5f}")
    log(f"Validation MAE:         {val_mae:.5f} (in gamma units, 1.0=neutral)")
    log(f"Validation Correlation: {corr:.4f}")
    log(f"Predicted Val Range:    [{y_pred_val.min():.3f}, {y_pred_val.max():.3f}]")
    log(f"Predicted Val Mean:     {y_pred_val.mean():.3f} (target mean: {y_val.mean():.3f})")

    # Neutral accuracy
    neutral_mask = np.abs(y_val - 1.0) < 0.02
    boost_mask = y_val > 1.02
    crush_mask = y_val < 0.98
    if neutral_mask.sum() > 0:
        log(f"  Neutral MAE: {np.abs(y_pred_val[neutral_mask] - y_val[neutral_mask]).mean():.5f} "
            f"(n={neutral_mask.sum():,})")
    if boost_mask.sum() > 0:
        log(f"  Boost MAE:   {np.abs(y_pred_val[boost_mask] - y_val[boost_mask]).mean():.5f} "
            f"(n={boost_mask.sum():,})")
    if crush_mask.sum() > 0:
        log(f"  Crush MAE:   {np.abs(y_pred_val[crush_mask] - y_val[crush_mask]).mean():.5f} "
            f"(n={crush_mask.sum():,})")

    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-15:][::-1]
    log(f"\nTop 15 features:")
    for idx in top_idx:
        log(f"  {feat_names[idx]:35s}  importance={importances[idx]:.5f}")

    log(f"\nSaving pickle model to {MODEL_PKL}...")
    with open(MODEL_PKL, "wb") as f:
        pickle.dump({
            "model": model,
            "feat_cols": feat_names,
            "mode": "gamma",
            "train_mae": train_mae,
            "val_mae": val_mae,
            "mae": val_mae,
            "corr": corr,
        }, f)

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
    )

    repo_plxgb = Path(__file__).resolve().parent.parent / "xgb_gamma_model.plxgb"
    import shutil
    shutil.copy2(str(MODEL_PLXGB), str(repo_plxgb))
    log(f"Copied to repo binary: {repo_plxgb}")

    log("Done.")
    log_fh.close()


if __name__ == "__main__":
    main()
