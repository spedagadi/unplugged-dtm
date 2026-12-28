"""
train_xgb_shadow_decomposed.py — Decomposed Shadow Toe-Lift Head
================================================================
Target is UNIPOLAR in [0, 0.4]: "how much toe-lift does this scene need?"
Baseline is MSE regression → pulled toward ~0.04 (dataset mean), missing
both the "leave it alone" cases and the strong-lift cases.

Decomposition:
  1. Binary classifier (XGBClassifier): {no-lift, lift}  split at |y| < tau
  2. Lift-magnitude regressor: trained only on lift samples, target = y
Inference:
  hard  = 0 if P(no-lift) >= 0.5, else mag(x)
  soft  = P(lift) * mag(x)                        (hedges toward mean)
  gated = hard when max(P) is confident, else soft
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

# Target config (matches train_xgb_shadow_model.py)
CLIP_LO, CLIP_HI = 0.0, 0.40
NEUTRAL_TAU      = 0.02       # |y| < tau = no-lift class
CLS_NOLIFT, CLS_LIFT = 0, 1
CLASS_NAMES = ["no-lift", "lift"]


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


def compute_shadow_target(df):
    """Replicates train_xgb_shadow_model.py formula exactly."""
    raw_offset = df["trim_2081_offset"].fillna(2048.0).values.astype(np.float32)
    shadow_dev = df["shadow_dev"].fillna(0.0).values.astype(np.float32)
    lift_delta   = np.maximum(0.0, raw_offset - 2048.0) / (2269.0 - 2048.0)
    shadow_crush = np.clip(np.maximum(0.0, -shadow_dev) / 0.10, 0.0, 1.0)
    y = np.clip((lift_delta * 0.60 + shadow_crush * 0.40) * 0.40, CLIP_LO, CLIP_HI).astype(np.float32)
    return y


def load_split(path, split_name):
    log(f"Loading {split_name} from {path} ...")
    t0 = time.time()
    df = pd.read_csv(path)
    log(f"  {len(df):,} rows in {time.time()-t0:.1f}s")
    y = compute_shadow_target(df)
    X, feat_names = build_features(df)
    nolift = (y < NEUTRAL_TAU).mean()
    log(f"  y: mean={y.mean():.4f}  std={y.std():.4f}  range=[{y.min():.3f},{y.max():.3f}]")
    log(f"  classes @ tau={NEUTRAL_TAU}: no-lift={nolift*100:.1f}%  lift={(1-nolift)*100:.1f}%")
    return X, y, feat_names


def train_single_baseline(X_tr, y_tr, X_va, y_va, args):
    model = xgb.XGBRegressor(
        tree_method="hist", device="cpu",
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model


def train_decomposed(X_tr, y_tr, X_va, y_va, args):
    cls_tr = (y_tr >= NEUTRAL_TAU).astype(np.int32)
    cls_va = (y_va >= NEUTRAL_TAU).astype(np.int32)
    counts = np.bincount(cls_tr, minlength=2)
    log(f"  Train class counts: no-lift={counts[0]:,}  lift={counts[1]:,}")

    log("  Training binary classifier (no-lift vs lift) ...")
    t0 = time.time()
    clf = xgb.XGBClassifier(
        tree_method="hist", device="cpu",
        objective="binary:logistic",
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        random_state=42, eval_metric="logloss",
    )
    clf.fit(X_tr, cls_tr, eval_set=[(X_va, cls_va)], verbose=False)
    log(f"    classifier trained in {time.time()-t0:.1f}s")

    mask = cls_tr == CLS_LIFT
    log(f"  Training lift-magnitude regressor on {mask.sum():,} lift samples ...")
    t0 = time.time()
    reg = xgb.XGBRegressor(
        tree_method="hist", device="cpu",
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42,
    )
    m_va = cls_va == CLS_LIFT
    reg.fit(X_tr[mask], y_tr[mask],
            eval_set=[(X_va[m_va], y_va[m_va])] if m_va.sum() else None,
            verbose=False)
    log(f"    lift regressor trained in {time.time()-t0:.1f}s")
    return {"clf": clf, "reg": reg}


def predict_decomposed(models, X, mode="hard"):
    clf, reg = models["clf"], models["reg"]
    p_lift = clf.predict_proba(X)[:, 1].astype(np.float32)   # (N,)
    mag = np.clip(reg.predict(X), CLIP_LO, CLIP_HI).astype(np.float32)

    if mode == "hard":
        pred = np.where(p_lift >= 0.5, mag, 0.0).astype(np.float32)
    elif mode == "soft":
        pred = (p_lift * mag).astype(np.float32)
    elif mode == "gated":
        # Confident if P(lift) > 0.6 or P(no-lift) > 0.6, else soft
        conf = (p_lift >= 0.60) | (p_lift <= 0.40)
        hard = np.where(p_lift >= 0.5, mag, 0.0).astype(np.float32)
        soft = (p_lift * mag).astype(np.float32)
        pred = np.where(conf, hard, soft).astype(np.float32)
    else:
        raise ValueError(mode)
    return pred, p_lift


def eval_block(name, y_true, y_pred):
    mae  = float(np.abs(y_pred - y_true).mean())
    corr = float(np.corrcoef(y_pred, y_true)[0, 1])
    bias = float((y_pred - y_true).mean())
    nolift_m = y_true <  NEUTRAL_TAU
    lift_m   = y_true >= NEUTRAL_TAU
    # Direction-style accuracy: correct lift vs no-lift decision
    pred_lift = y_pred >= NEUTRAL_TAU
    true_lift = y_true >= NEUTRAL_TAU
    dir_acc = float((pred_lift == true_lift).mean())
    print()
    print(f"  ─── {name} ───")
    print(f"    MAE               = {mae:.5f}")
    print(f"    Correlation       = {corr:.4f}")
    print(f"    Signed bias       = {bias:+.5f}")
    print(f"    Decision acc      = {dir_acc*100:.1f}%  (lift vs no-lift @ tau={NEUTRAL_TAU})")
    print(f"    Pred range        = [{y_pred.min():.4f}, {y_pred.max():.4f}]  std={y_pred.std():.4f}")
    if nolift_m.sum():
        print(f"    No-lift MAE = {np.abs(y_pred[nolift_m]-y_true[nolift_m]).mean():.5f}  "
              f"(n={nolift_m.sum():,}, pred_mean={y_pred[nolift_m].mean():+.4f})")
    if lift_m.sum():
        print(f"    Lift    MAE = {np.abs(y_pred[lift_m]-y_true[lift_m]).mean():.5f}  "
              f"(n={lift_m.sum():,}, pred_mean={y_pred[lift_m].mean():+.4f}, true_mean={y_true[lift_m].mean():+.4f})")
    return {"mae": mae, "corr": corr, "bias": bias, "dir_acc": dir_acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path.home() / "mnt" / "unplugged-rk3588" / "TrainData"))
    ap.add_argument("--n-estimators", type=int, default=600)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.05)
    args = ap.parse_args()

    log("=" * 72)
    log("DECOMPOSED SHADOW TOE-LIFT MODEL — binary classifier + conditional magnitude")
    log(f"n_estimators={args.n_estimators}  max_depth={args.max_depth}  lr={args.lr}")
    log("=" * 72)

    train_path = Path(args.data_dir) / "train_dataset.csv"
    val_path   = Path(args.data_dir) / "val_dataset.csv"
    X_tr, y_tr, feat_names = load_split(train_path, "train")
    X_va, y_va, _          = load_split(val_path,   "val")
    log(f"\nShapes: X_train={X_tr.shape}  X_val={X_va.shape}")

    log("\n>>> Training SINGLE-REGRESSOR baseline...")
    t0 = time.time()
    single = train_single_baseline(X_tr, y_tr, X_va, y_va, args)
    log(f"    baseline trained in {time.time()-t0:.1f}s")
    y_pred_single = single.predict(X_va).astype(np.float32)

    log("\n>>> Training DECOMPOSED model...")
    t0 = time.time()
    models = train_decomposed(X_tr, y_tr, X_va, y_va, args)
    log(f"    decomposed trained in {time.time()-t0:.1f}s")

    y_pred_hard,  p_lift = predict_decomposed(models, X_va, "hard")
    y_pred_soft,  _      = predict_decomposed(models, X_va, "soft")
    y_pred_gated, _      = predict_decomposed(models, X_va, "gated")

    print("\n" + "=" * 72)
    print("VALIDATION RESULTS")
    print("=" * 72)
    spline_mae = float(np.abs(y_va - 0.0).mean())  # baseline = predict 0
    print(f"\nNo-op baseline MAE (predict 0) = {spline_mae:.5f}")
    r_single = eval_block("Single regressor (baseline)",       y_va, y_pred_single)
    r_hard   = eval_block("Decomposed  (hard)",                y_va, y_pred_hard)
    r_soft   = eval_block("Decomposed  (soft expected value)", y_va, y_pred_soft)
    r_gated  = eval_block("Decomposed  (gated)",               y_va, y_pred_gated)

    cls_va = (y_va >= NEUTRAL_TAU).astype(np.int32)
    cls_pred = (p_lift >= 0.5).astype(np.int32)
    print(f"\n  Binary classifier (lift vs no-lift) on val:")
    print(f"    Accuracy = {accuracy_score(cls_va, cls_pred)*100:.2f}%")
    cm = confusion_matrix(cls_va, cls_pred, labels=[0,1])
    print(f"    Confusion (rows=true, cols=pred)  order=[no-lift,lift]")
    for i, name in enumerate(CLASS_NAMES):
        print(f"      true={name:<8s}  " + "  ".join(f"{v:>6,d}" for v in cm[i])
              + f"   (recall={cm[i,i]/max(1,cm[i].sum())*100:.1f}%)")

    print("\n" + "=" * 72)
    print("HEADLINE COMPARISON")
    print("=" * 72)
    print(f"  {'Method':<36s} {'MAE':>8s} {'Corr':>7s} {'DecAcc%':>8s} {'Bias':>9s}")
    print("  " + "-" * 70)
    for name, r in [
        ("single regressor (baseline)",    r_single),
        ("decomposed hard",                r_hard),
        ("decomposed soft (expected val)", r_soft),
        ("decomposed gated",               r_gated),
    ]:
        print(f"  {name:<36s} {r['mae']:>8.5f} {r['corr']:>7.4f} "
              f"{r['dir_acc']*100:>7.2f} {r['bias']:>+9.5f}")
    print(f"  {'(no-op baseline predict 0)':<36s} {spline_mae:>8.5f} "
          f"{'—':>7s} {'—':>8s} {'—':>9s}")


if __name__ == "__main__":
    main()
