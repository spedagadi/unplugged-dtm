"""
train_xgb_gamma_decomposed_nits.py — Decomposed + Target-Nits Conditioned
=========================================================================
Adds target display peak as the 89th feature, and stacks the three per-target
label rows (trim_2081/2851/3079 = 100/600/1000 nit) as separate training
samples sharing the same 88 pixel features. Net effect: one model that
serves all three (and interpolated) target peaks; 3× effective training data.

Baselines reported for honest comparison:
  A) BASELINE_100     : original decomposed, trained only on trim_2081.
                        Eval'd on val-2081.  (current production surrogate)
  B) STACKED_SINGLE   : single regressor trained on all 3 targets with
                        target_nits feature. Eval'd per-target.
                        (Isolates the stacking benefit from decomposition.)
  C) STACKED_DECOMP   : decomposed classifier + magnitude heads trained on
                        all 3 targets.  Eval'd per-target.  (The new model.)

At inference the renderer passes the display's measured peak as target_nits.
"""
import argparse, time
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

# Target nits config
# Named trim columns use SMPTE PQ encoded values corresponding to:
TRIM_TO_NITS = {"2081": 100, "2851": 600, "3079": 1000}
# Normalise PQ value to [0,1] as the 89th feature
NITS_FEATURE_SCALE = 4095.0

GAMMA_LO, GAMMA_HI = 0.5, 1.5
NEUTRAL_CENTER = 1.0
NEUTRAL_TAU    = 0.02
CLS_CRUSH, CLS_NEUTRAL, CLS_BOOST = 0, 1, 2
CLASS_NAMES = ["crush","neutral","boost"]


def log(m=""): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def build_base_X(df):
    """88-feature base vector, identical to the existing decomposed script."""
    feats = [c for c in FEAT_COLS if c in df.columns]
    X = df[feats].values.astype(np.float32)
    N = len(df)
    top = (df["top_bar_norm"].values.astype(np.float32).reshape(-1,1)
           if "top_bar_norm" in df.columns else np.zeros((N,1),dtype=np.float32))
    bot = (df["bottom_bar_norm"].values.astype(np.float32).reshape(-1,1)
           if "bottom_bar_norm" in df.columns else np.zeros((N,1),dtype=np.float32))
    comp = (0.5444 / np.clip(df["maxscl"].values.astype(np.float32), 1e-6, None)
            ).astype(np.float32).reshape(-1,1)
    X = np.hstack([X, top, bot, comp])
    assert X.shape[1] == 88
    return X


def gamma_from_power(power):
    power = np.asarray(power, dtype=np.float32)
    valid = (power >= 200) & (power <= 4095)
    y = np.clip(2048.0 / np.where(valid, power, 1.0), GAMMA_LO, GAMMA_HI).astype(np.float32)
    return y, valid


def load_split_single_target(path, target_key, split_name):
    """Build (X, y) for ONE target column — baseline A path."""
    log(f"[single-target '{target_key}'] Loading {split_name} from {path} ...")
    df = pd.read_csv(path)
    y, valid = gamma_from_power(df[f"trim_{target_key}_power"].values)
    df = df.loc[valid].reset_index(drop=True)
    y  = y[valid]
    X  = build_base_X(df)
    log(f"  rows={len(df):,}  gamma mean={y.mean():.4f} std={y.std():.4f}")
    return X, y


def load_split_stacked(path, split_name):
    """
    Stacks 3 copies of each scene (one per target). Returns:
        X_stacked : (3N_valid, 89)  — 88 base features + target_nits_pq_norm
        y_stacked : (3N_valid,)     — gamma per target
        d_stacked : (3N_valid,)     — delta = y - 1.0
        tkey_arr  : (3N_valid,)     — '2081'|'2851'|'3079' tag per row
    """
    log(f"[stacked] Loading {split_name} from {path} ...")
    df = pd.read_csv(path)
    X_base = build_base_X(df)
    N = len(df)
    log(f"  base rows: {N:,}   → stacking x3 targets")

    xs, ys, ds, tags = [], [], [], []
    for tkey, nits in TRIM_TO_NITS.items():
        power_col = f"trim_{tkey}_power"
        y_t, valid = gamma_from_power(df[power_col].values)
        y_t = y_t[valid]
        Xt  = X_base[valid]
        # 89th feature: target peak encoded as the trim's PQ code / 4095
        t_feat = np.full((len(y_t), 1), float(tkey) / NITS_FEATURE_SCALE, dtype=np.float32)
        Xt = np.hstack([Xt, t_feat])
        d_t = y_t - NEUTRAL_CENTER
        xs.append(Xt); ys.append(y_t); ds.append(d_t)
        tags.append(np.full(len(y_t), tkey, dtype=object))
        log(f"    target {tkey} ({nits:>4d} nit):  rows={len(y_t):,}  "
            f"gamma mean={y_t.mean():.4f}  classes "
            f"crush={(d_t<-NEUTRAL_TAU).mean()*100:.0f}% "
            f"neu={(np.abs(d_t)<=NEUTRAL_TAU).mean()*100:.0f}% "
            f"boost={(d_t>NEUTRAL_TAU).mean()*100:.0f}%")
    X = np.vstack(xs); y = np.concatenate(ys); d = np.concatenate(ds)
    tkey_arr = np.concatenate(tags)
    log(f"  stacked rows: {len(y):,}  (X shape {X.shape})")
    return X, y, d, tkey_arr


def make_xgb_reg(args):
    return xgb.XGBRegressor(
        tree_method="hist", device="cpu",
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42,
    )

def make_xgb_clf(args):
    return xgb.XGBClassifier(
        tree_method="hist", device="cpu",
        objective="multi:softprob", num_class=3,
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.lr, subsample=0.85, colsample_bytree=0.80,
        random_state=42, eval_metric="mlogloss",
    )


def train_decomposed(X_tr, d_tr, args):
    cls_tr = np.where(d_tr < -NEUTRAL_TAU, CLS_CRUSH,
             np.where(d_tr >  NEUTRAL_TAU, CLS_BOOST, CLS_NEUTRAL)).astype(np.int32)
    counts = np.bincount(cls_tr, minlength=3)
    log(f"  stacked train class counts: crush={counts[0]:,}  "
        f"neutral={counts[1]:,}  boost={counts[2]:,}")
    log("  training 3-class classifier (88+1 features) ...")
    t0 = time.time()
    clf = make_xgb_clf(args).fit(X_tr, cls_tr, verbose=False)
    log(f"    done in {time.time()-t0:.1f}s")

    m_c = cls_tr == CLS_CRUSH
    log(f"  training crush-magnitude regressor on {m_c.sum():,} ...")
    t0 = time.time()
    reg_c = make_xgb_reg(args).fit(X_tr[m_c], -d_tr[m_c], verbose=False)
    log(f"    done in {time.time()-t0:.1f}s")

    m_b = cls_tr == CLS_BOOST
    log(f"  training boost-magnitude regressor on {m_b.sum():,} ...")
    t0 = time.time()
    reg_b = make_xgb_reg(args).fit(X_tr[m_b], d_tr[m_b], verbose=False)
    log(f"    done in {time.time()-t0:.1f}s")
    return {"clf": clf, "reg_c": reg_c, "reg_b": reg_b}


def predict_gated(models, X):
    clf, reg_c, reg_b = models["clf"], models["reg_c"], models["reg_b"]
    proba = clf.predict_proba(X)
    mag_c = np.clip(reg_c.predict(X), 0.0, 0.5)
    mag_b = np.clip(reg_b.predict(X), 0.0, 0.5)
    cls = np.argmax(proba, axis=1)
    maxp = proba.max(axis=1)
    hard = np.where(cls==CLS_CRUSH, -mag_c, np.where(cls==CLS_BOOST, mag_b, 0.0)).astype(np.float32)
    soft = (proba[:,CLS_BOOST]*mag_b - proba[:,CLS_CRUSH]*mag_c).astype(np.float32)
    d = np.where(maxp >= 0.55, hard, soft).astype(np.float32)
    y = np.clip(NEUTRAL_CENTER + d, GAMMA_LO, GAMMA_HI).astype(np.float32)
    return y, proba


def score(y_true, y_pred):
    mae = float(np.abs(y_pred - y_true).mean())
    if y_true.std() > 0:
        corr = float(np.corrcoef(y_pred, y_true)[0,1])
    else:
        corr = float("nan")
    bias = float((y_pred - y_true).mean())
    # direction (crush vs boost, excl. near-neutral in TRUE)
    d_t = y_true - NEUTRAL_CENTER
    d_p = y_pred - NEUTRAL_CENTER
    pred_dir = np.sign(np.where(np.abs(d_p) < 0.005, 0, d_p))
    true_dir = np.sign(np.where(np.abs(d_t) < 0.005, 0, d_t))
    nontriv = true_dir != 0
    dir_acc = float((pred_dir[nontriv] == true_dir[nontriv]).mean()) if nontriv.sum() else float("nan")
    return mae, corr, bias, dir_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path.home() / "mnt" / "unplugged-rk3588" / "TrainData"))
    ap.add_argument("--n-estimators", type=int, default=400)
    ap.add_argument("--max-depth",    type=int, default=6)
    ap.add_argument("--lr",           type=float, default=0.05)
    args = ap.parse_args()

    log("=" * 74)
    log("GAMMA — Decomposed + Target-Nits Conditioned")
    log(f"n_est={args.n_estimators}  depth={args.max_depth}  lr={args.lr}")
    log("=" * 74)
    tr_path = Path(args.data_dir) / "train_dataset.csv"
    va_path = Path(args.data_dir) / "val_dataset.csv"

    # ---- Baseline A: single-target, decomposed on trim_2081 only (status quo surrogate)
    log("\n>>> A) Baseline — decomposed trained on trim_2081 ONLY")
    X_tr_A, y_tr_A = load_split_single_target(tr_path, "2081", "train")
    X_va_A, y_va_A = load_split_single_target(va_path, "2081", "val")
    d_tr_A = y_tr_A - NEUTRAL_CENTER
    # Pad with a dummy 89th feature (target_nits for trim_2081) so the model
    # sees the SAME shape as the stacked one. Easier apples-to-apples.
    nits_tr = np.full((len(X_tr_A),1), 2081/NITS_FEATURE_SCALE, dtype=np.float32)
    nits_va = np.full((len(X_va_A),1), 2081/NITS_FEATURE_SCALE, dtype=np.float32)
    X_tr_A = np.hstack([X_tr_A, nits_tr])
    X_va_A = np.hstack([X_va_A, nits_va])
    log(f"  X_train={X_tr_A.shape}  X_val={X_va_A.shape}")
    models_A = train_decomposed(X_tr_A, d_tr_A, args)
    y_pred_A, _ = predict_gated(models_A, X_va_A)
    mae_A, corr_A, bias_A, dir_A = score(y_va_A, y_pred_A)
    log(f"  val MAE={mae_A:.5f}  corr={corr_A:+.4f}  bias={bias_A:+.5f}  dir_acc={dir_A*100:.1f}%")

    # ---- Baselines B and C: stacked
    log("\n>>> Building stacked dataset (all 3 targets)...")
    X_tr_S, y_tr_S, d_tr_S, tkey_tr_S = load_split_stacked(tr_path, "train")
    X_va_S, y_va_S, d_va_S, tkey_va_S = load_split_stacked(va_path, "val")

    # ---- B) stacked single regressor baseline (isolates the stacking effect)
    log("\n>>> B) Stacked SINGLE regressor (no decomposition, with target_nits feature)")
    t0 = time.time()
    single_B = make_xgb_reg(args).fit(X_tr_S, y_tr_S, verbose=False)
    log(f"  trained in {time.time()-t0:.1f}s")
    y_pred_B_all = single_B.predict(X_va_S).astype(np.float32)

    # ---- C) stacked decomposed (classifier + 2 magnitudes)
    log("\n>>> C) Stacked DECOMPOSED (classifier + conditional magnitudes)")
    models_C = train_decomposed(X_tr_S, d_tr_S, args)
    y_pred_C_all, _ = predict_gated(models_C, X_va_S)

    # ---- Report per-target
    print("\n" + "=" * 90)
    print("PER-TARGET VALIDATION RESULTS")
    print("=" * 90)
    print(f"  {'Model':<30s} {'target':>8s} {'N':>8s} {'MAE':>9s} {'Corr':>7s} {'DirAcc%':>8s} {'Bias':>9s}")
    print("  " + "-" * 86)

    # Baseline A only has an eval on trim_2081; report it labelled appropriately
    print(f"  {'A) baseline (2081 only, decomp)':<30s} "
          f"{'2081':>8s} {len(y_va_A):>8,d} {mae_A:>9.5f} {corr_A:>+7.4f} "
          f"{dir_A*100:>7.2f} {bias_A:>+9.5f}")

    for tkey in ("2081","2851","3079"):
        m = tkey_va_S == tkey
        if not m.sum(): continue
        for name, y_pred_all in [("B) stacked single", y_pred_B_all),
                                  ("C) stacked decomposed",   y_pred_C_all)]:
            y_p = y_pred_all[m]
            y_t = y_va_S[m]
            mae, corr, bias, dir_acc = score(y_t, y_p)
            print(f"  {name:<30s} {tkey:>8s} {m.sum():>8,d} {mae:>9.5f} {corr:>+7.4f} "
                  f"{dir_acc*100:>7.2f} {bias:>+9.5f}")

    # ---- Pooled "overall" across all 3 targets for B and C (shows general-purpose quality)
    print("  " + "-" * 86)
    for name, y_pred_all in [("B) stacked single — pooled", y_pred_B_all),
                              ("C) stacked decomposed — pooled",   y_pred_C_all)]:
        mae, corr, bias, dir_acc = score(y_va_S, y_pred_all)
        print(f"  {name:<30s} {'ALL':>8s} {len(y_va_S):>8,d} {mae:>9.5f} {corr:>+7.4f} "
              f"{dir_acc*100:>7.2f} {bias:>+9.5f}")

    # ---- Headline comparison on the production-relevant slice (val-2081)
    print("\n" + "=" * 90)
    print("HEADLINE ON val-2081 (the slice today's production model is evaluated on)")
    print("=" * 90)
    m2081 = tkey_va_S == "2081"
    mae_B_2081, corr_B_2081, bias_B_2081, dir_B_2081 = score(y_va_S[m2081], y_pred_B_all[m2081])
    mae_C_2081, corr_C_2081, bias_C_2081, dir_C_2081 = score(y_va_S[m2081], y_pred_C_all[m2081])
    print(f"  {'Method':<36s} {'MAE':>9s} {'Corr':>7s} {'DirAcc%':>8s} {'Bias':>9s}")
    print("  " + "-" * 72)
    print(f"  {'A) decomp, 2081-only train':<36s} {mae_A:>9.5f} {corr_A:>+7.4f} "
          f"{dir_A*100:>7.2f} {bias_A:>+9.5f}")
    print(f"  {'B) stacked single + nits feat':<36s} {mae_B_2081:>9.5f} {corr_B_2081:>+7.4f} "
          f"{dir_B_2081*100:>7.2f} {bias_B_2081:>+9.5f}")
    print(f"  {'C) stacked decomp + nits feat':<36s} {mae_C_2081:>9.5f} {corr_C_2081:>+7.4f} "
          f"{dir_C_2081*100:>7.2f} {bias_C_2081:>+9.5f}")

    # ---- Feature-importance for the stacked classifier (does target_nits actually rank high?)
    importances = models_C["clf"].feature_importances_
    # construct feature-name vector
    feat_cols_available = [c for c in FEAT_COLS if c in pd.read_csv(tr_path, nrows=0).columns]
    feat_names = feat_cols_available + ["top_bar_norm","bottom_bar_norm","_compression_strength","target_nits_pq"]
    top = np.argsort(importances)[-12:][::-1]
    print("\nTop 12 features in STACKED classifier:")
    for idx in top:
        print(f"  {feat_names[idx]:<35s} {importances[idx]:.5f}"
              + ("    ← conditioning feature" if feat_names[idx] == "target_nits_pq" else ""))


if __name__ == "__main__":
    main()
