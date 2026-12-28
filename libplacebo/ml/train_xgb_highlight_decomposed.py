"""
train_xgb_highlight_decomposed.py — Decomposed Highlight Head
=============================================================
Replaces the single highlight-delta regressor with a 3-stage decomposition
that structurally avoids regression-to-mean collapse on bimodal targets.

Architecture:
  1. Direction classifier (XGBClassifier, 3 classes):
         {crush, neutral, boost}  defined by |y| threshold tau (default 0.02)
  2. Crush-magnitude regressor (XGBRegressor):
         trained only on crush samples, target = -y (positive)
  3. Boost-magnitude regressor (XGBRegressor):
         trained only on boost samples, target = +y (positive)

Inference:
  hard = {0 if argmax=neutral,
          -mag_crush(x) if argmax=crush,
          +mag_boost(x) if argmax=boost}
  soft = P(boost)*mag_boost(x) - P(crush)*mag_crush(x)
         (reported for comparison; can hedge toward mean, so we track both)

Also re-trains the single-regressor baseline on the SAME features/split so
the comparison is apples-to-apples.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix

# ---------------------------------------------------------------------------
# Feature columns — must match train_xgb_highlight_model.py exactly (88 feats)
# ---------------------------------------------------------------------------
BASE_FEATURE_COLS_V2 = (
    ["maxscl", "average_maxrgb", "fraction_bright_pixels"]
    + [f"distrib_val_{i}" for i in range(3, 9)]
)
SAT_3X3_COLS = (
    [f"zone_mean_3x3_r{r}_c{c}" for r in range(3) for c in range(3)]
    + [f"zone_max_3x3_r{r}_c{c}"  for r in range(3) for c in range(3)]
)
SAT_5X5_COLS = (
    [f"zone_mean_5x5_r{r}_c{c}" for r in range(5) for c in range(5)]
    + [f"zone_max_5x5_r{r}_c{c}"  for r in range(5) for c in range(5)]
)
SPLINE_KM_COLS = [f"spline_km_{i}" for i in range(8)]

FEAT_COLS = BASE_FEATURE_COLS_V2 + SAT_3X3_COLS + SAT_5X5_COLS + SPLINE_KM_COLS

# ---------------------------------------------------------------------------
# Highlight target config (matches existing train_xgb_highlight_model.py)
# ---------------------------------------------------------------------------
KNOT_INDICES    = [round(k * 255 / 7) for k in range(8)]   # [0,36,73,109,146,182,219,255]
HIGHLIGHT_KNOTS = [6, 7]
XS_HIGHLIGHT    = np.array([KNOT_INDICES[k] / 255.0 for k in HIGHLIGHT_KNOTS], dtype=np.float32)
CLIP_LO = -0.30
CLIP_HI =  0.50

# ---------------------------------------------------------------------------
# Decomposition hyperparameters
# ---------------------------------------------------------------------------
NEUTRAL_TAU = 0.02   # |y| < tau = neutral (same threshold as original eval)
CLS_CRUSH, CLS_NEUTRAL, CLS_BOOST = 0, 1, 2
CLASS_NAMES = ["crush", "neutral", "boost"]

# RPU polynomial coefficient scaling (from dv_coef_model.py)
COEF_SCALE = 1.0 / (2 ** 23)
MAX_SEGS   = 8
MAX_PIV    = 9
INPUT_MAX  = 1023.0


def log(msg=""):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Vectorised gold-curve sampling at the two highlight knots only
# ---------------------------------------------------------------------------
def eval_gold_at_highlight_knots(df):
    """
    For each row, reconstruct the gold RPU polynomial and evaluate it at
    xs = [219/255, 1.0]. Returns:
        gold_at_hi : [N, 2] float32  (NaN for invalid rows)
        valid_mask : [N]  bool       (True where RPU parsed cleanly)
    """
    N = len(df)
    xs = XS_HIGHLIGHT                                  # (2,)
    gold = np.full((N, len(xs)), np.nan, dtype=np.float32)

    poly_pivots_raw = df["poly_pivots"].astype(str).values
    n_segs_arr      = df["poly_num_segs"].fillna(0).astype(int).values

    seg_order_cols = [f"seg{s}_order" for s in range(MAX_SEGS)]
    seg_c0_cols    = [f"seg{s}_c0"    for s in range(MAX_SEGS)]
    seg_c1_cols    = [f"seg{s}_c1"    for s in range(MAX_SEGS)]
    seg_c2_cols    = [f"seg{s}_c2"    for s in range(MAX_SEGS)]

    orders = df[seg_order_cols].fillna(2).values.astype(np.int32)        # (N, 8)
    c0s    = df[seg_c0_cols].fillna(0).values.astype(np.float64) * COEF_SCALE
    c1s    = df[seg_c1_cols].fillna(0).values.astype(np.float64) * COEF_SCALE
    c2s    = df[seg_c2_cols].fillna(0).values.astype(np.float64) * COEF_SCALE

    valid = np.zeros(N, dtype=bool)

    for i in range(N):
        n_segs = int(n_segs_arr[i])
        if n_segs < 1:
            continue
        try:
            raw_deltas = [float(p) for p in poly_pivots_raw[i].split()]
        except Exception:
            continue
        if len(raw_deltas) < 2:
            continue
        pivots = np.cumsum(raw_deltas) / INPUT_MAX

        # Evaluate at each x in xs
        out = np.zeros(len(xs), dtype=np.float32)
        ok = True
        for j, x in enumerate(xs):
            # Find segment index: last pivot where x >= pivot
            s = 0
            n_use = min(n_segs, len(pivots) - 1, MAX_SEGS)
            for k in range(n_use):
                if x >= pivots[k]:
                    s = k
            if orders[i, s] == 1:
                y = c0s[i, s] + c1s[i, s] * x
            else:
                y = c0s[i, s] + c1s[i, s] * x + c2s[i, s] * x * x
            if not np.isfinite(y):
                ok = False
                break
            out[j] = y
        if ok:
            gold[i] = out
            valid[i] = True

    return gold, valid


# ---------------------------------------------------------------------------
# Feature matrix builder (identical shape to existing script: 88 features)
# ---------------------------------------------------------------------------
def build_features(df):
    feat_cols_available = [c for c in FEAT_COLS if c in df.columns]
    X_base = df[feat_cols_available].values.astype(np.float32)

    N = len(df)
    top_bar = (
        df["top_bar_norm"].values.astype(np.float32).reshape(-1, 1)
        if "top_bar_norm" in df.columns else np.zeros((N, 1), dtype=np.float32)
    )
    bottom_bar = (
        df["bottom_bar_norm"].values.astype(np.float32).reshape(-1, 1)
        if "bottom_bar_norm" in df.columns else np.zeros((N, 1), dtype=np.float32)
    )
    maxscl_col = df["maxscl"].values.astype(np.float32)
    comp = (0.5444 / np.clip(maxscl_col, 1e-6, None)).astype(np.float32).reshape(-1, 1)

    X = np.hstack([X_base, top_bar, bottom_bar, comp])
    feat_names = feat_cols_available + ["top_bar_norm", "bottom_bar_norm", "_compression_strength"]

    if len(feat_names) != 88:
        raise ValueError(f"Expected 88 features, got {len(feat_names)}")
    return X, feat_names


def load_split(path, split_name):
    log(f"Loading {split_name} from {path} ...")
    t0 = time.time()
    df = pd.read_csv(path)
    log(f"  {len(df):,} rows in {time.time()-t0:.1f}s")

    log(f"  Reconstructing gold curve at highlight knots...")
    t0 = time.time()
    gold_hi, valid = eval_gold_at_highlight_knots(df)
    log(f"  done in {time.time()-t0:.1f}s  valid={valid.sum():,}/{len(df):,}")

    df_v = df.iloc[valid].reset_index(drop=True)
    gold_hi = gold_hi[valid]

    spline_knots = df_v[SPLINE_KM_COLS].values.astype(np.float32)
    spline_at_hi = spline_knots[:, HIGHLIGHT_KNOTS]

    y_raw = (gold_hi - spline_at_hi).mean(axis=1).astype(np.float32)
    y = np.clip(y_raw, CLIP_LO, CLIP_HI)

    X, feat_names = build_features(df_v)

    crush_frac   = (y < -NEUTRAL_TAU).mean()
    neutral_frac = (np.abs(y) <= NEUTRAL_TAU).mean()
    boost_frac   = (y > NEUTRAL_TAU).mean()

    log(f"  target y:  mean={y.mean():+.4f}  std={y.std():.4f}  "
        f"range=[{y.min():+.3f}, {y.max():+.3f}]")
    log(f"  classes @ tau={NEUTRAL_TAU}:  "
        f"crush={crush_frac*100:.1f}%  neutral={neutral_frac*100:.1f}%  "
        f"boost={boost_frac*100:.1f}%")

    return X, y, feat_names


# ---------------------------------------------------------------------------
# Main training / eval
# ---------------------------------------------------------------------------
def train_single_baseline(X_tr, y_tr, X_va, y_va, args):
    """Single regressor — matches train_xgb_highlight_model.py structure."""
    model = xgb.XGBRegressor(
        tree_method="hist", device="cpu",
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model


def train_decomposed(X_tr, y_tr, X_va, y_va, args):
    """
    Returns a dict:
        {clf, reg_crush, reg_boost}
    """
    cls_tr = np.where(y_tr < -NEUTRAL_TAU, CLS_CRUSH,
             np.where(y_tr >  NEUTRAL_TAU, CLS_BOOST, CLS_NEUTRAL)).astype(np.int32)
    cls_va = np.where(y_va < -NEUTRAL_TAU, CLS_CRUSH,
             np.where(y_va >  NEUTRAL_TAU, CLS_BOOST, CLS_NEUTRAL)).astype(np.int32)

    # Class counts — optionally inverse-freq weighted (default: off, for calibrated probs)
    counts = np.bincount(cls_tr, minlength=3)
    log(f"  Train class counts: crush={counts[0]:,}  neutral={counts[1]:,}  boost={counts[2]:,}")
    if args.class_weight == "inv_freq":
        cls_weights = (len(cls_tr) / (3 * np.clip(counts, 1, None))).astype(np.float32)
        sample_w = cls_weights[cls_tr]
        log(f"  Using inverse-freq class weights: {cls_weights}")
    elif args.class_weight == "sqrt_inv_freq":
        cls_weights = np.sqrt(len(cls_tr) / (3 * np.clip(counts, 1, None))).astype(np.float32)
        sample_w = cls_weights[cls_tr]
        log(f"  Using sqrt-inv-freq class weights: {cls_weights}")
    else:
        sample_w = None
        log(f"  No class weighting (natural prior → calibrated probabilities)")

    log("  Training direction classifier (3-class softmax) ...")
    t0 = time.time()
    clf = xgb.XGBClassifier(
        tree_method="hist", device="cpu",
        objective="multi:softprob", num_class=3,
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        random_state=42, eval_metric="mlogloss",
    )
    clf.fit(X_tr, cls_tr, sample_weight=sample_w,
            eval_set=[(X_va, cls_va)], verbose=False)
    log(f"    classifier trained in {time.time()-t0:.1f}s")

    # ---- Crush magnitude regressor (target = -y, trained only on crush) ----
    mask_crush_tr = cls_tr == CLS_CRUSH
    log(f"  Training crush-magnitude regressor on {mask_crush_tr.sum():,} samples ...")
    t0 = time.time()
    reg_crush = xgb.XGBRegressor(
        tree_method="hist", device="cpu",
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42,
    )
    mask_crush_va = cls_va == CLS_CRUSH
    reg_crush.fit(
        X_tr[mask_crush_tr], -y_tr[mask_crush_tr],
        eval_set=[(X_va[mask_crush_va], -y_va[mask_crush_va])] if mask_crush_va.sum() else None,
        verbose=False,
    )
    log(f"    crush regressor trained in {time.time()-t0:.1f}s")

    # ---- Boost magnitude regressor (target = +y, trained only on boost) ----
    mask_boost_tr = cls_tr == CLS_BOOST
    log(f"  Training boost-magnitude regressor on {mask_boost_tr.sum():,} samples ...")
    t0 = time.time()
    reg_boost = xgb.XGBRegressor(
        tree_method="hist", device="cpu",
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42,
    )
    mask_boost_va = cls_va == CLS_BOOST
    reg_boost.fit(
        X_tr[mask_boost_tr], y_tr[mask_boost_tr],
        eval_set=[(X_va[mask_boost_va], y_va[mask_boost_va])] if mask_boost_va.sum() else None,
        verbose=False,
    )
    log(f"    boost regressor trained in {time.time()-t0:.1f}s")

    return {"clf": clf, "reg_crush": reg_crush, "reg_boost": reg_boost}


def predict_decomposed(models, X, mode="hard"):
    clf, reg_crush, reg_boost = models["clf"], models["reg_crush"], models["reg_boost"]
    proba = clf.predict_proba(X)                 # (N, 3) order: crush, neutral, boost
    mag_crush = np.clip(reg_crush.predict(X), 0.0, -CLIP_LO)
    mag_boost = np.clip(reg_boost.predict(X), 0.0,  CLIP_HI)

    if mode == "hard":
        cls = np.argmax(proba, axis=1)
        pred = np.where(
            cls == CLS_CRUSH, -mag_crush,
            np.where(cls == CLS_BOOST, mag_boost, 0.0),
        ).astype(np.float32)
    elif mode == "soft":
        # Expected value: hedges toward mean
        pred = (proba[:, CLS_BOOST] * mag_boost
                - proba[:, CLS_CRUSH] * mag_crush).astype(np.float32)
    elif mode == "gated":
        # Commit to hard argmax only when the classifier is confident, else soft.
        # Threshold chosen to admit roughly the top half of predictions as "confident".
        cls = np.argmax(proba, axis=1)
        maxp = proba.max(axis=1)
        hard_pred = np.where(
            cls == CLS_CRUSH, -mag_crush,
            np.where(cls == CLS_BOOST, mag_boost, 0.0),
        ).astype(np.float32)
        soft_pred = (proba[:, CLS_BOOST] * mag_boost
                     - proba[:, CLS_CRUSH] * mag_crush).astype(np.float32)
        confident = maxp >= 0.55
        pred = np.where(confident, hard_pred, soft_pred).astype(np.float32)
    else:
        raise ValueError(mode)
    return pred, proba


def eval_block(name, y_true, y_pred):
    mae  = float(np.abs(y_pred - y_true).mean())
    corr = float(np.corrcoef(y_pred, y_true)[0, 1])

    crush_m = y_true < -NEUTRAL_TAU
    boost_m = y_true >  NEUTRAL_TAU
    neutr_m = np.abs(y_true) <= NEUTRAL_TAU

    pred_dir = np.sign(np.where(np.abs(y_pred) < 0.005, 0, y_pred))
    true_dir = np.sign(np.where(np.abs(y_true) < 0.005, 0, y_true))
    nontriv = true_dir != 0
    dir_acc = float((pred_dir[nontriv] == true_dir[nontriv]).mean()) if nontriv.sum() else float("nan")

    # Signed bias (does the method chronically under/overshoot?)
    bias = float((y_pred - y_true).mean())

    print()
    print(f"  ─── {name} ───")
    print(f"    MAE               = {mae:.5f}")
    print(f"    Correlation       = {corr:.4f}")
    print(f"    Signed bias       = {bias:+.5f}  (mean of pred - true)")
    print(f"    Direction acc     = {dir_acc*100:.1f}%  (non-neutral, sign(pred)==sign(true))")
    print(f"    Pred range        = [{y_pred.min():+.4f}, {y_pred.max():+.4f}]  "
          f"std={y_pred.std():.4f}")
    if crush_m.sum():
        print(f"    Crush   MAE = {np.abs(y_pred[crush_m]-y_true[crush_m]).mean():.5f}  "
              f"(n={crush_m.sum():,}, pred_mean={y_pred[crush_m].mean():+.4f})")
    if neutr_m.sum():
        print(f"    Neutral MAE = {np.abs(y_pred[neutr_m]-y_true[neutr_m]).mean():.5f}  "
              f"(n={neutr_m.sum():,}, pred_mean={y_pred[neutr_m].mean():+.4f})")
    if boost_m.sum():
        print(f"    Boost   MAE = {np.abs(y_pred[boost_m]-y_true[boost_m]).mean():.5f}  "
              f"(n={boost_m.sum():,}, pred_mean={y_pred[boost_m].mean():+.4f})")
    return {"mae": mae, "corr": corr, "bias": bias, "dir_acc": dir_acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path.home() / "mnt" / "unplugged-rk3588" / "TrainData"))
    ap.add_argument("--n-estimators", type=int, default=600)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--class-weight", choices=["none", "inv_freq", "sqrt_inv_freq"],
                    default="none",
                    help="Classifier sample weighting (default: none, calibrated probs)")
    args = ap.parse_args()

    log("=" * 72)
    log("DECOMPOSED HIGHLIGHT MODEL — classifier + conditional magnitude")
    log(f"n_estimators={args.n_estimators}  max_depth={args.max_depth}  lr={args.lr}")
    log("=" * 72)

    train_path = Path(args.data_dir) / "train_dataset.csv"
    val_path   = Path(args.data_dir) / "val_dataset.csv"

    X_tr, y_tr, feat_names = load_split(train_path, "train")
    X_va, y_va, _          = load_split(val_path,   "val")
    log(f"\nShapes: X_train={X_tr.shape}  X_val={X_va.shape}")

    # ---------- Baseline: single regressor ----------
    log("\n>>> Training SINGLE-REGRESSOR baseline (same arch as existing script)...")
    t0 = time.time()
    single = train_single_baseline(X_tr, y_tr, X_va, y_va, args)
    log(f"    baseline trained in {time.time()-t0:.1f}s")
    y_pred_single = single.predict(X_va).astype(np.float32)

    # ---------- Decomposed ----------
    log("\n>>> Training DECOMPOSED model (classifier + 2 conditional regressors)...")
    t0 = time.time()
    models = train_decomposed(X_tr, y_tr, X_va, y_va, args)
    log(f"    decomposed trained in {time.time()-t0:.1f}s")

    y_pred_hard, proba = predict_decomposed(models, X_va, "hard")
    y_pred_soft, _     = predict_decomposed(models, X_va, "soft")
    y_pred_gated, _    = predict_decomposed(models, X_va, "gated")

    # ---------- Report ----------
    print("\n" + "=" * 72)
    print("VALIDATION RESULTS")
    print("=" * 72)

    spline_mae = float(np.abs(y_va).mean())
    print(f"\nSpline baseline MAE (predicts 0 everywhere) = {spline_mae:.5f}")

    r_single = eval_block("Single regressor (baseline)",       y_va, y_pred_single)
    r_hard   = eval_block("Decomposed  (hard argmax)",         y_va, y_pred_hard)
    r_soft   = eval_block("Decomposed  (soft expected value)", y_va, y_pred_soft)
    r_gated  = eval_block("Decomposed  (gated hard/soft)",     y_va, y_pred_gated)

    # Classifier-standalone accuracy
    cls_va = np.where(y_va < -NEUTRAL_TAU, CLS_CRUSH,
             np.where(y_va >  NEUTRAL_TAU, CLS_BOOST, CLS_NEUTRAL)).astype(np.int32)
    cls_pred = np.argmax(proba, axis=1)
    print("\n  Direction classifier (3-class) on val:")
    print(f"    Accuracy      = {accuracy_score(cls_va, cls_pred)*100:.2f}%")
    cm = confusion_matrix(cls_va, cls_pred, labels=[0, 1, 2])
    print(f"    Confusion matrix (rows=true, cols=pred)  order=[crush,neutral,boost]")
    for i, name in enumerate(CLASS_NAMES):
        row_sum = max(1, cm[i].sum())
        print(f"      true={name:<8s}  " + "  ".join(f"{v:>6,d}" for v in cm[i])
              + f"   (recall={cm[i, i]/row_sum*100:.1f}%)")

    # Headline comparison
    print("\n" + "=" * 72)
    print("HEADLINE COMPARISON  (lower MAE / higher dir_acc / higher corr = better)")
    print("=" * 72)
    hdr = f"  {'Method':<36s} {'MAE':>8s} {'Corr':>7s} {'DirAcc%':>8s} {'Bias':>9s}"
    print(hdr)
    print("  " + "-" * 70)
    for name, r in [
        ("single regressor (baseline)",     r_single),
        ("decomposed hard (argmax)",        r_hard),
        ("decomposed soft (expected val)",  r_soft),
        ("decomposed gated (hard if conf)", r_gated),
    ]:
        print(f"  {name:<36s} {r['mae']:>8.5f} {r['corr']:>7.4f} "
              f"{r['dir_acc']*100:>7.2f} {r['bias']:>+9.5f}")
    print(f"  {'(spline baseline y=0)':<36s} {spline_mae:>8.5f} "
          f"{'—':>7s} {'—':>8s} {'—':>9s}")


if __name__ == "__main__":
    main()
