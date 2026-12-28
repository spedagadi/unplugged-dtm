"""
train_xgb_gamma_decomposed.py — Decomposed L2 Gamma Head
========================================================
Target is BIPOLAR around 1.0 (y > 1.0 = more contrast, y < 1.0 = less).
Same 3-class decomposition as highlight but with the neutral centre shifted:
     crush   = y < 1.0 - tau   (less contrast — rare, ~3%)
     neutral = |y - 1.0| <= tau (no change,     ~36%)
     boost   = y > 1.0 + tau   (more contrast,  ~61%)

Internally we work with the signed delta d = y - 1.0 ∈ [-0.5, 0.5]
so the architecture matches the highlight script exactly.
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix

BASE_FEATURE_COLS_V2 = (
    ["maxscl","average_maxrgb","fraction_bright_pixels"]
    + [f"distrib_val_{i}" for i in range(3,9)]
)
SAT_3X3 = ([f"zone_mean_3x3_r{r}_c{c}" for r in range(3) for c in range(3)]
         + [f"zone_max_3x3_r{r}_c{c}"  for r in range(3) for c in range(3)])
SAT_5X5 = ([f"zone_mean_5x5_r{r}_c{c}" for r in range(5) for c in range(5)]
         + [f"zone_max_5x5_r{r}_c{c}"  for r in range(5) for c in range(5)])
SPLINE_KM = [f"spline_km_{i}" for i in range(8)]
FEAT_COLS = BASE_FEATURE_COLS_V2 + SAT_3X3 + SAT_5X5 + SPLINE_KM

# Gamma target config (matches train_xgb_l2_power.py)
GAMMA_LO, GAMMA_HI = 0.5, 1.5        # final clip range (on gamma itself)
NEUTRAL_CENTER     = 1.0             # "no change" value for gamma
NEUTRAL_TAU        = 0.02            # |y - 1| < tau = neutral
CLS_CRUSH, CLS_NEUTRAL, CLS_BOOST = 0, 1, 2
CLASS_NAMES = ["crush", "neutral", "boost"]


def log(msg=""):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_features(df):
    feat_cols_available = [c for c in FEAT_COLS if c in df.columns]
    X_base = df[feat_cols_available].values.astype(np.float32)
    N = len(df)
    top_bar = (df["top_bar_norm"].values.astype(np.float32).reshape(-1,1)
               if "top_bar_norm" in df.columns else np.zeros((N,1),dtype=np.float32))
    bottom_bar = (df["bottom_bar_norm"].values.astype(np.float32).reshape(-1,1)
                  if "bottom_bar_norm" in df.columns else np.zeros((N,1),dtype=np.float32))
    maxscl_col = df["maxscl"].values.astype(np.float32)
    comp = (0.5444 / np.clip(maxscl_col, 1e-6, None)).astype(np.float32).reshape(-1,1)
    X = np.hstack([X_base, top_bar, bottom_bar, comp])
    feat_names = feat_cols_available + ["top_bar_norm","bottom_bar_norm","_compression_strength"]
    if len(feat_names) != 88:
        raise ValueError(f"Expected 88 features, got {len(feat_names)}")
    return X, feat_names


def load_split(path, split_name):
    log(f"Loading {split_name} from {path} ...")
    t0 = time.time()
    df = pd.read_csv(path)
    log(f"  {len(df):,} rows in {time.time()-t0:.1f}s")

    power = df["trim_2081_power"].values.astype(np.float32)
    valid = (power >= 200) & (power <= 4095)
    df = df.loc[valid].reset_index(drop=True)
    power = power[valid]
    y = np.clip(2048.0 / power, GAMMA_LO, GAMMA_HI).astype(np.float32)
    X, feat_names = build_features(df)

    d = y - NEUTRAL_CENTER   # signed delta
    crush_frac   = (d < -NEUTRAL_TAU).mean()
    neutral_frac = (np.abs(d) <= NEUTRAL_TAU).mean()
    boost_frac   = (d >  NEUTRAL_TAU).mean()
    log(f"  gamma y: mean={y.mean():.4f}  std={y.std():.4f}  range=[{y.min():.3f},{y.max():.3f}]")
    log(f"  delta d: mean={d.mean():+.4f}  std={d.std():.4f}  range=[{d.min():+.3f},{d.max():+.3f}]")
    log(f"  classes @ tau={NEUTRAL_TAU}: crush={crush_frac*100:.1f}%  "
        f"neutral={neutral_frac*100:.1f}%  boost={boost_frac*100:.1f}%")
    return X, y, d, feat_names


def train_single_baseline(X_tr, y_tr, X_va, y_va, args):
    """Trains on raw gamma y (same as production script)."""
    model = xgb.XGBRegressor(
        tree_method="hist", device="cpu",
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model


def train_decomposed(X_tr, d_tr, X_va, d_va, args):
    cls_tr = np.where(d_tr < -NEUTRAL_TAU, CLS_CRUSH,
             np.where(d_tr >  NEUTRAL_TAU, CLS_BOOST, CLS_NEUTRAL)).astype(np.int32)
    cls_va = np.where(d_va < -NEUTRAL_TAU, CLS_CRUSH,
             np.where(d_va >  NEUTRAL_TAU, CLS_BOOST, CLS_NEUTRAL)).astype(np.int32)
    counts = np.bincount(cls_tr, minlength=3)
    log(f"  Train class counts: crush={counts[0]:,}  neutral={counts[1]:,}  boost={counts[2]:,}")

    log("  Training 3-class direction classifier ...")
    t0 = time.time()
    clf = xgb.XGBClassifier(
        tree_method="hist", device="cpu",
        objective="multi:softprob", num_class=3,
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        random_state=42, eval_metric="mlogloss",
    )
    clf.fit(X_tr, cls_tr, eval_set=[(X_va, cls_va)], verbose=False)
    log(f"    classifier trained in {time.time()-t0:.1f}s")

    # Crush-magnitude: target = -d (positive), trained on crush samples
    m_crush = cls_tr == CLS_CRUSH
    log(f"  Training crush-magnitude regressor on {m_crush.sum():,} samples ...")
    t0 = time.time()
    reg_crush = xgb.XGBRegressor(
        tree_method="hist", device="cpu",
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42,
    )
    m_crush_va = cls_va == CLS_CRUSH
    reg_crush.fit(
        X_tr[m_crush], -d_tr[m_crush],
        eval_set=[(X_va[m_crush_va], -d_va[m_crush_va])] if m_crush_va.sum() else None,
        verbose=False,
    )
    log(f"    crush regressor trained in {time.time()-t0:.1f}s")

    # Boost-magnitude: target = +d, trained on boost samples
    m_boost = cls_tr == CLS_BOOST
    log(f"  Training boost-magnitude regressor on {m_boost.sum():,} samples ...")
    t0 = time.time()
    reg_boost = xgb.XGBRegressor(
        tree_method="hist", device="cpu",
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42,
    )
    m_boost_va = cls_va == CLS_BOOST
    reg_boost.fit(
        X_tr[m_boost], d_tr[m_boost],
        eval_set=[(X_va[m_boost_va], d_va[m_boost_va])] if m_boost_va.sum() else None,
        verbose=False,
    )
    log(f"    boost regressor trained in {time.time()-t0:.1f}s")

    return {"clf": clf, "reg_crush": reg_crush, "reg_boost": reg_boost}


def predict_decomposed_gamma(models, X, mode="hard"):
    """Returns predicted GAMMA (not delta) so it compares directly to the baseline."""
    clf = models["clf"]
    reg_crush = models["reg_crush"]
    reg_boost = models["reg_boost"]
    proba = clf.predict_proba(X)                   # (N, 3)
    mag_crush = np.clip(reg_crush.predict(X), 0.0, abs(GAMMA_LO - NEUTRAL_CENTER))  # [0, 0.5]
    mag_boost = np.clip(reg_boost.predict(X), 0.0,     GAMMA_HI - NEUTRAL_CENTER)   # [0, 0.5]

    if mode == "hard":
        cls = np.argmax(proba, axis=1)
        d = np.where(
            cls == CLS_CRUSH, -mag_crush,
            np.where(cls == CLS_BOOST, mag_boost, 0.0),
        ).astype(np.float32)
    elif mode == "soft":
        d = (proba[:, CLS_BOOST] * mag_boost
             - proba[:, CLS_CRUSH] * mag_crush).astype(np.float32)
    elif mode == "gated":
        cls = np.argmax(proba, axis=1)
        maxp = proba.max(axis=1)
        hard_d = np.where(
            cls == CLS_CRUSH, -mag_crush,
            np.where(cls == CLS_BOOST, mag_boost, 0.0),
        ).astype(np.float32)
        soft_d = (proba[:, CLS_BOOST] * mag_boost
                  - proba[:, CLS_CRUSH] * mag_crush).astype(np.float32)
        d = np.where(maxp >= 0.55, hard_d, soft_d).astype(np.float32)
    else:
        raise ValueError(mode)
    y_pred = np.clip(NEUTRAL_CENTER + d, GAMMA_LO, GAMMA_HI).astype(np.float32)
    return y_pred, proba


def eval_block(name, y_true, y_pred):
    mae  = float(np.abs(y_pred - y_true).mean())
    corr = float(np.corrcoef(y_pred, y_true)[0, 1])
    bias = float((y_pred - y_true).mean())
    # Direction
    d_true = y_true - NEUTRAL_CENTER
    d_pred = y_pred - NEUTRAL_CENTER
    pred_dir = np.sign(np.where(np.abs(d_pred) < 0.005, 0, d_pred))
    true_dir = np.sign(np.where(np.abs(d_true) < 0.005, 0, d_true))
    nontriv = true_dir != 0
    dir_acc = float((pred_dir[nontriv] == true_dir[nontriv]).mean()) if nontriv.sum() else float("nan")

    crush_m = d_true < -NEUTRAL_TAU
    neutr_m = np.abs(d_true) <= NEUTRAL_TAU
    boost_m = d_true >  NEUTRAL_TAU
    print()
    print(f"  ─── {name} ───")
    print(f"    MAE               = {mae:.5f}  (gamma units, 1.0 = neutral)")
    print(f"    Correlation       = {corr:.4f}")
    print(f"    Signed bias       = {bias:+.5f}")
    print(f"    Direction acc     = {dir_acc*100:.1f}%  (crush vs boost, excl. near-neutral)")
    print(f"    Pred range        = [{y_pred.min():.4f}, {y_pred.max():.4f}]  std={y_pred.std():.4f}")
    if crush_m.sum():
        print(f"    Crush   MAE = {np.abs(y_pred[crush_m]-y_true[crush_m]).mean():.5f}  "
              f"(n={crush_m.sum():,}, pred_mean={y_pred[crush_m].mean():.4f}, true_mean={y_true[crush_m].mean():.4f})")
    if neutr_m.sum():
        print(f"    Neutral MAE = {np.abs(y_pred[neutr_m]-y_true[neutr_m]).mean():.5f}  "
              f"(n={neutr_m.sum():,}, pred_mean={y_pred[neutr_m].mean():.4f})")
    if boost_m.sum():
        print(f"    Boost   MAE = {np.abs(y_pred[boost_m]-y_true[boost_m]).mean():.5f}  "
              f"(n={boost_m.sum():,}, pred_mean={y_pred[boost_m].mean():.4f}, true_mean={y_true[boost_m].mean():.4f})")
    return {"mae": mae, "corr": corr, "bias": bias, "dir_acc": dir_acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path.home() / "mnt" / "unplugged-rk3588" / "TrainData"))
    ap.add_argument("--n-estimators", type=int, default=500)  # production uses 500
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.05)
    args = ap.parse_args()

    log("=" * 72)
    log("DECOMPOSED GAMMA (L2 POWER) MODEL — 3-class classifier + conditional magnitudes")
    log(f"n_estimators={args.n_estimators}  max_depth={args.max_depth}  lr={args.lr}")
    log("=" * 72)

    X_tr, y_tr, d_tr, feat_names = load_split(Path(args.data_dir) / "train_dataset.csv", "train")
    X_va, y_va, d_va, _          = load_split(Path(args.data_dir) / "val_dataset.csv",   "val")
    log(f"\nShapes: X_train={X_tr.shape}  X_val={X_va.shape}")

    log("\n>>> Training SINGLE-REGRESSOR baseline...")
    t0 = time.time()
    single = train_single_baseline(X_tr, y_tr, X_va, y_va, args)
    log(f"    baseline trained in {time.time()-t0:.1f}s")
    y_pred_single = single.predict(X_va).astype(np.float32)

    log("\n>>> Training DECOMPOSED model...")
    t0 = time.time()
    models = train_decomposed(X_tr, d_tr, X_va, d_va, args)
    log(f"    decomposed trained in {time.time()-t0:.1f}s")

    y_pred_hard,  proba = predict_decomposed_gamma(models, X_va, "hard")
    y_pred_soft,  _     = predict_decomposed_gamma(models, X_va, "soft")
    y_pred_gated, _     = predict_decomposed_gamma(models, X_va, "gated")

    print("\n" + "=" * 72)
    print("VALIDATION RESULTS")
    print("=" * 72)
    spline_mae = float(np.abs(y_va - NEUTRAL_CENTER).mean())  # neutral baseline = predict 1.0
    print(f"\nNeutral baseline MAE (predict 1.0) = {spline_mae:.5f}")
    r_single = eval_block("Single regressor (baseline)",       y_va, y_pred_single)
    r_hard   = eval_block("Decomposed  (hard argmax)",         y_va, y_pred_hard)
    r_soft   = eval_block("Decomposed  (soft expected value)", y_va, y_pred_soft)
    r_gated  = eval_block("Decomposed  (gated hard/soft)",     y_va, y_pred_gated)

    cls_va = np.where(d_va < -NEUTRAL_TAU, CLS_CRUSH,
             np.where(d_va >  NEUTRAL_TAU, CLS_BOOST, CLS_NEUTRAL)).astype(np.int32)
    cls_pred = np.argmax(proba, axis=1)
    print(f"\n  3-class classifier on val:")
    print(f"    Accuracy = {accuracy_score(cls_va, cls_pred)*100:.2f}%")
    cm = confusion_matrix(cls_va, cls_pred, labels=[0,1,2])
    for i, name in enumerate(CLASS_NAMES):
        row_sum = max(1, cm[i].sum())
        print(f"      true={name:<8s}  " + "  ".join(f"{v:>6,d}" for v in cm[i])
              + f"   (recall={cm[i,i]/row_sum*100:.1f}%)")

    print("\n" + "=" * 72)
    print("HEADLINE COMPARISON  (lower MAE / higher corr / higher dir_acc = better)")
    print("=" * 72)
    print(f"  {'Method':<36s} {'MAE':>8s} {'Corr':>7s} {'DirAcc%':>8s} {'Bias':>9s}")
    print("  " + "-" * 70)
    for name, r in [
        ("single regressor (baseline)",    r_single),
        ("decomposed hard (argmax)",       r_hard),
        ("decomposed soft (expected val)", r_soft),
        ("decomposed gated",               r_gated),
    ]:
        print(f"  {name:<36s} {r['mae']:>8.5f} {r['corr']:>7.4f} "
              f"{r['dir_acc']*100:>7.2f} {r['bias']:>+9.5f}")
    print(f"  {'(neutral baseline predict 1.0)':<36s} {spline_mae:>8.5f} "
          f"{'—':>7s} {'—':>8s} {'—':>9s}")


if __name__ == "__main__":
    main()
