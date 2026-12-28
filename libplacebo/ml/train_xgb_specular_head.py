"""
train_xgb_specular_head.py — Specular-Preservation ML Head (4th head)
=====================================================================
Target : gold_curve(x=0.98) − spline(x=0.98)  clipped to ≥ 0
         = how much the colourist pushed the specular region ABOVE a
         smooth highlight shoulder (preservation of point-light punch).

Architecture (same decomposed pattern as the other heads):
  - Binary classifier  {no-specular-preserve, specular-preserve}
    split at target > SPEC_THRESHOLD (default 0.10)
  - Magnitude regressor trained only on specular-preserve samples
  - Features: existing 88 + 1 engineered  ("spec_sparsity" = maxscl*(1 − frac_br))

At inference the renderer receives one new scalar `uMLSpec`. Apply only
when the classifier says specular-preserve (hard gate) or blend by the
classifier's probability (soft).

Writes a pickle so the model can be loaded by the export step later.
"""
import time, pickle, argparse
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix

BASE_FEATURE_COLS_V2 = (["maxscl","average_maxrgb","fraction_bright_pixels"]
                        + [f"distrib_val_{i}" for i in range(3,9)])
SAT_3X3 = ([f"zone_mean_3x3_r{r}_c{c}" for r in range(3) for c in range(3)]
         + [f"zone_max_3x3_r{r}_c{c}"  for r in range(3) for c in range(3)])
SAT_5X5 = ([f"zone_mean_5x5_r{r}_c{c}" for r in range(5) for c in range(5)]
         + [f"zone_max_5x5_r{r}_c{c}"  for r in range(5) for c in range(5)])
SPLINE_KM = [f"spline_km_{i}" for i in range(8)]
FEAT_COLS = BASE_FEATURE_COLS_V2 + SAT_3X3 + SAT_5X5 + SPLINE_KM

COEF_SCALE = 1.0/(2**23)
MAX_SEGS = 8
INPUT_MAX = 1023.0
# v3 target: SECOND DIFFERENCE (discrete curvature) of the gold curve
# in the specular region. For three equally-spaced x values a, b, c:
#   curvature = gold(c) - 2*gold(b) + gold(a)
#   < 0  → concave (normal rolloff shoulder; most scenes)
#   = 0  → linear
#   > 0  → convex (a bump above the smooth trajectory = specular preservation)
# We pick a,b,c symmetric around the deep specular region.
SPEC_XS = np.array([0.90, 0.94, 0.98], dtype=np.float32)  # for 2nd difference
# Based on observed train distribution: median=+0.002, p95=+0.003, max=+0.044 (long tail).
# Target is unimodal rather than bimodal → single regressor is the right fit.
# Threshold used only for per-title reporting of "scenes flagged by prediction".
SPEC_THRESHOLD = 0.003   # above p95 of training distribution → clearly specular
TARGET_CLIP_HI = 0.05    # realistic max
CLS_NO, CLS_YES = 0, 1


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def eval_gold_at(df, xs):
    N = len(df)
    out = np.full((N, len(xs)), np.nan, dtype=np.float32)
    valid = np.zeros(N, dtype=bool)
    n_segs_arr = df["poly_num_segs"].fillna(0).astype(int).values
    pivots_raw = df["poly_pivots"].astype(str).values
    orders = df[[f"seg{s}_order" for s in range(MAX_SEGS)]].fillna(2).values.astype(np.int32)
    c0 = df[[f"seg{s}_c0" for s in range(MAX_SEGS)]].fillna(0).values.astype(np.float64) * COEF_SCALE
    c1 = df[[f"seg{s}_c1" for s in range(MAX_SEGS)]].fillna(0).values.astype(np.float64) * COEF_SCALE
    c2 = df[[f"seg{s}_c2" for s in range(MAX_SEGS)]].fillna(0).values.astype(np.float64) * COEF_SCALE
    for i in range(N):
        n_segs = int(n_segs_arr[i])
        if n_segs < 1: continue
        try:
            raw = [float(p) for p in pivots_raw[i].split()]
        except Exception: continue
        if len(raw) < 2: continue
        pivots = np.cumsum(raw) / INPUT_MAX
        n_use = min(n_segs, len(pivots)-1, MAX_SEGS)
        ys = np.zeros(len(xs), dtype=np.float32); ok = True
        for j, x in enumerate(xs):
            s = 0
            for k in range(n_use):
                if x >= pivots[k]: s = k
            if orders[i, s] == 1:
                y = c0[i, s] + c1[i, s] * x
            else:
                y = c0[i, s] + c1[i, s] * x + c2[i, s] * x * x
            if not np.isfinite(y): ok = False; break
            ys[j] = y
        if ok:
            out[i] = ys; valid[i] = True
    return out, valid


def build_features_89(df):
    """88 base features + 1 new engineered 'spec_sparsity' feature."""
    feats = [c for c in FEAT_COLS if c in df.columns]
    X = df[feats].values.astype(np.float32)
    N = len(df)
    top = (df["top_bar_norm"].values.astype(np.float32).reshape(-1,1)
           if "top_bar_norm" in df.columns else np.zeros((N,1),dtype=np.float32))
    bot = (df["bottom_bar_norm"].values.astype(np.float32).reshape(-1,1)
           if "bottom_bar_norm" in df.columns else np.zeros((N,1),dtype=np.float32))
    maxscl  = df["maxscl"].values.astype(np.float32)
    frac_br = df["fraction_bright_pixels"].values.astype(np.float32)
    comp    = (0.5444 / np.clip(maxscl, 1e-6, None)).astype(np.float32).reshape(-1,1)
    # Engineered feature: validated specular detector (corr +0.344 with overshoot)
    spec_sparsity = (maxscl * (1.0 - np.clip(frac_br, 0, 1))).astype(np.float32).reshape(-1,1)
    X = np.hstack([X, top, bot, comp, spec_sparsity])
    feat_names = feats + ["top_bar_norm","bottom_bar_norm","_compression_strength","spec_sparsity"]
    assert len(feat_names) == 89, len(feat_names)
    return X, feat_names


def load_split(path, split_name):
    log(f"Loading {split_name} from {path} ...")
    t0 = time.time()
    df = pd.read_csv(path)
    log(f"  {len(df):,} rows in {time.time()-t0:.1f}s")

    log("  Reconstructing gold curve at 3 symmetric xs for 2nd-difference curvature ...")
    t0 = time.time()
    gold_at, valid = eval_gold_at(df, SPEC_XS)
    log(f"    done in {time.time()-t0:.1f}s valid={valid.sum():,}/{len(df):,}")

    # v3 target: second difference (discrete curvature)
    #   curvature = gold(c) - 2*gold(b) + gold(a)   for equally-spaced a<b<c
    #   > 0 means convex ("bump" above smooth trajectory) = specular preservation
    gold_a = gold_at[:, 0]   # x=0.90
    gold_b = gold_at[:, 1]   # x=0.94
    gold_c = gold_at[:, 2]   # x=0.98
    curvature = (gold_c - 2.0 * gold_b + gold_a).astype(np.float32)

    # Inspect raw curvature distribution (BEFORE clipping) so the threshold is sensible.
    finite_pre = np.isfinite(curvature)
    if finite_pre.sum():
        q = np.percentile(curvature[finite_pre], [5, 25, 50, 75, 90, 95, 99])
        log(f"  raw curvature distribution: mean={curvature[finite_pre].mean():+.4f}  "
            f"std={curvature[finite_pre].std():.4f}  "
            f"range=[{curvature[finite_pre].min():+.4f},{curvature[finite_pre].max():+.4f}]")
        log(f"    p5={q[0]:+.4f}  p25={q[1]:+.4f}  p50={q[2]:+.4f}  p75={q[3]:+.4f}  "
            f"p90={q[4]:+.4f}  p95={q[5]:+.4f}  p99={q[6]:+.4f}")
        log(f"    fraction with POSITIVE curvature (specular bump): "
            f"{(curvature[finite_pre] > 0).mean()*100:.1f}%")

    # Keep only the POSITIVE part — negative = normal concave shoulder (no action needed)
    target = np.clip(np.nan_to_num(curvature, nan=0.0, posinf=TARGET_CLIP_HI, neginf=0.0),
                     0.0, TARGET_CLIP_HI)

    finite = np.isfinite(gold_a) & np.isfinite(gold_b) & np.isfinite(gold_c)
    valid = valid & finite

    df_v = df.loc[valid].reset_index(drop=True)
    y = target[valid]
    X, feat_names = build_features_89(df_v)
    # Final NaN guard on features (a stray nan in any zone feature would crash too)
    nan_rows = ~np.isfinite(X).all(axis=1)
    if nan_rows.any():
        log(f"  WARNING: {nan_rows.sum()} rows had NaN/inf in features, dropping them")
        keep = ~nan_rows
        X = X[keep]; y = y[keep]
        df_v = df_v.loc[keep].reset_index(drop=True)

    n_pos = (y > SPEC_THRESHOLD).sum()
    log(f"  target overshoot: mean={y.mean():.4f}  std={y.std():.4f}  "
        f"range=[{y.min():.3f},{y.max():.3f}]")
    log(f"  classes @ τ={SPEC_THRESHOLD}: preserve={n_pos:,} ({n_pos/len(y)*100:.1f}%)  "
        f"no-preserve={len(y)-n_pos:,} ({(1-n_pos/len(y))*100:.1f}%)")
    return X, y, feat_names, df_v


def train_single_baseline(X_tr, y_tr, args):
    model = xgb.XGBRegressor(tree_method="hist", device="cpu",
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42)
    model.fit(X_tr, y_tr, verbose=False)
    return model


def train_decomposed(X_tr, y_tr, args):
    cls = (y_tr > SPEC_THRESHOLD).astype(np.int32)
    counts = np.bincount(cls, minlength=2)
    log(f"  class counts: no-preserve={counts[0]:,}  preserve={counts[1]:,}")

    log("  training binary specular classifier ...")
    t0 = time.time()
    clf = xgb.XGBClassifier(tree_method="hist", device="cpu",
        objective="binary:logistic",
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        random_state=42, eval_metric="logloss")
    clf.fit(X_tr, cls, verbose=False)
    log(f"    done in {time.time()-t0:.1f}s")

    mask = cls == CLS_YES
    log(f"  training preserve-magnitude regressor on {mask.sum():,} samples ...")
    t0 = time.time()
    reg = xgb.XGBRegressor(tree_method="hist", device="cpu",
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42)
    reg.fit(X_tr[mask], y_tr[mask], verbose=False)
    log(f"    done in {time.time()-t0:.1f}s")
    return {"clf": clf, "reg": reg}


def predict(models, X, mode="gated"):
    p = models["clf"].predict_proba(X)[:, 1].astype(np.float32)
    mag = np.clip(models["reg"].predict(X), 0, TARGET_CLIP_HI).astype(np.float32)
    if mode == "hard":
        return np.where(p >= 0.5, mag, 0.0).astype(np.float32), p
    elif mode == "soft":
        return (p * mag).astype(np.float32), p
    elif mode == "gated":
        conf = (p >= 0.6) | (p <= 0.4)
        return np.where(conf, np.where(p >= 0.5, mag, 0.0), p * mag).astype(np.float32), p
    raise ValueError(mode)


def score(y_true, y_pred):
    mae  = float(np.abs(y_pred - y_true).mean())
    corr = float(np.corrcoef(y_pred, y_true)[0,1]) if y_true.std() > 1e-9 else float("nan")
    bias = float((y_pred - y_true).mean())
    # Decision accuracy: predicted-preserve vs true-preserve
    pred_preserve = y_pred > SPEC_THRESHOLD
    true_preserve = y_true > SPEC_THRESHOLD
    acc = float((pred_preserve == true_preserve).mean())
    return mae, corr, bias, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path.home() / "mnt" / "unplugged-rk3588" / "TrainData"))
    ap.add_argument("--n-estimators", type=int, default=400)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--out-dir", default=str(Path.home() / "mnt" / "unplugged-rk3588" / "libplacebo" / "ml" / "models"))
    args = ap.parse_args()

    log("=" * 74)
    log("SPECULAR-PRESERVATION HEAD v3 — second-difference curvature target")
    log(f"target: max(0, gold(0.98) − 2*gold(0.94) + gold(0.90))  threshold=+{SPEC_THRESHOLD:.4f}")
    log(f"n_estimators={args.n_estimators}  max_depth={args.max_depth}  lr={args.lr}")
    log("=" * 74)

    X_tr, y_tr, feat_names, df_tr = load_split(Path(args.data_dir) / "train_dataset.csv", "train")
    X_va, y_va, _,          df_va = load_split(Path(args.data_dir) / "val_dataset.csv",   "val")
    log(f"\nShapes: X_train={X_tr.shape}  X_val={X_va.shape}")

    # Single regressor — the right architecture for a unimodal target
    log("\n>>> SINGLE REGRESSOR (specular head — target is unimodal, decomposition doesn't apply)")
    t0 = time.time()
    single = train_single_baseline(X_tr, y_tr, args)
    log(f"  trained in {time.time()-t0:.1f}s")
    y_pred = single.predict(X_va).astype(np.float32)

    # No-op baseline: predict 0 everywhere
    mae_noop = float(np.abs(y_va).mean())
    mae, corr, bias, acc = score(y_va, y_pred)

    print("\n" + "=" * 90)
    print("VALIDATION — SPECULAR PRESERVATION HEAD (single regressor)")
    print("=" * 90)
    print(f"\n  Target: discrete 2nd-difference curvature of gold curve at x∈[0.90, 0.94, 0.98]")
    print(f"  Distribution (train): median={np.median(y_tr):.5f}  "
          f"p95={np.percentile(y_tr, 95):.5f}  max={y_tr.max():.5f}")
    print(f"  No-op baseline MAE (predict 0 everywhere): {mae_noop:.5f}\n")

    print(f"  {'Method':<36s} {'MAE':>8s} {'Corr':>7s} {'Bias':>9s}  {'MAE-lift':>10s}")
    print("  " + "-" * 75)
    print(f"  {'single regressor (specular head)':<36s} {mae:>8.5f} {corr:>+7.4f} "
          f"{bias:>+9.5f}  {(1 - mae/mae_noop)*100:>+9.2f}%")
    print(f"  {'(no-op baseline predict 0)':<36s} {mae_noop:>8.5f} {'—':>7s} {'—':>9s}  {'—':>10s}")

    # Per-decile MAE: where is the model best/worst?
    print(f"\n  Per-decile accuracy of the regression (sorted by TRUE curvature):")
    order = np.argsort(y_va)
    deciles = np.array_split(order, 10)
    print(f"    {'decile':<8s} {'true mean':>10s} {'pred mean':>10s} {'MAE':>10s}")
    for i, d in enumerate(deciles, 1):
        t_mean = float(y_va[d].mean())
        p_mean = float(y_pred[d].mean())
        d_mae  = float(np.abs(y_pred[d] - y_va[d]).mean())
        tag = "" if i < 10 else "  ← specular tail"
        print(f"    {i:>8d} {t_mean:>10.5f} {p_mean:>10.5f} {d_mae:>10.5f}{tag}")

    # Per-title ranking — where does the prediction say specular is strongest?
    titles = df_va["title_key"].values
    print(f"\n  Per-title ranking by mean predicted specular signal (val set):")
    print(f"    {'title':<30s} {'N':>6s}  {'pred mean':>10s}  {'gold mean':>10s}  {'pred>τ %':>9s}  {'gold>τ %':>9s}")
    rows = []
    for t in sorted(set(titles)):
        m = titles == t
        if not m.sum(): continue
        pm = float(y_pred[m].mean()); gm = float(y_va[m].mean())
        pp = float((y_pred[m] > SPEC_THRESHOLD).mean()) * 100
        tp = float((y_va[m]   > SPEC_THRESHOLD).mean()) * 100
        rows.append((t, m.sum(), pm, gm, pp, tp))
    rows.sort(key=lambda r: -r[2])
    for name, n, pm, gm, pp, tp in rows:
        print(f"    {name:<30s} {n:>6,d}  {pm:>10.5f}  {gm:>10.5f}  {pp:>8.1f}%  {tp:>8.1f}%")

    # Top-15 feature importances
    imp = single.feature_importances_
    top = np.argsort(imp)[-15:][::-1]
    print(f"\n  Top 15 features used by the specular regressor:")
    for i in top:
        tag = "   ← engineered specular feature" if feat_names[i] == "spec_sparsity" else ""
        print(f"    {feat_names[i]:<35s} {imp[i]:.5f}{tag}")

    # Save
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = out_dir / "xgb_specular_preserve.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump({"reg": single,
                     "feat_cols": feat_names,
                     "spec_threshold": SPEC_THRESHOLD, "spec_xs": SPEC_XS.tolist(),
                     "target_formula": "max(0, gold(0.98) - 2*gold(0.94) + gold(0.90))",
                     "target_clip_hi": TARGET_CLIP_HI,
                     "val_mae": mae, "val_corr": corr,
                     "noop_mae": mae_noop}, f)
    log(f"\nSaved single-regressor specular head to {pkl_path}")


if __name__ == "__main__":
    main()
