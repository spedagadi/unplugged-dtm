"""
train_xgb_mc_strength_decomposed.py — 4th ML head: Micro-Contrast Strength
===========================================================================
Binary-decomposed head (same architecture as shadow):
  Binary classifier   : {no_boost (target < 0.05), boost (target ≥ 0.05)}
  Magnitude regressor : trained only on boost class, target = mc_target

At inference:
  p_boost = sigmoid(classifier_logit)
  mag     = clipped magnitude prediction
  gated   = hard (mag if p_boost ≥ 0.5 else 0.0) when |p − 0.5| > 0.10
            else soft (p_boost × mag)

The target is pre-computed by mc_target_diagnostic_v2.py and saved to the
comparison_cache as {train,val}_mc_target_v2.npy.
"""
import argparse, pickle, time
from pathlib import Path
import numpy as np, xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix

TAU = 0.05           # binary split threshold on mc_target
MAX_MAG = 0.50       # magnitude clip (matches target clip)
CONF_HI = 0.60       # gated mode: confident boost
CONF_LO = 0.40       # gated mode: confident no-boost


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def mkreg(n, d=6, lr=0.05):
    return xgb.XGBRegressor(tree_method="hist", device="cpu",
        n_estimators=n, max_depth=d, learning_rate=lr,
        subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42)

def mkclf(n, d=6, lr=0.05):
    return xgb.XGBClassifier(tree_method="hist", device="cpu",
        objective="binary:logistic",
        n_estimators=n, max_depth=d, learning_rate=lr,
        subsample=0.85, colsample_bytree=0.80,
        random_state=42, eval_metric="logloss")


def add_spec_sparsity(X):
    """Append engineered feature #89: maxscl × (1 − fraction_bright_pixels)."""
    # Feature indices: maxscl=0, fraction_bright_pixels=2
    maxscl  = X[:, 0]
    frac_br = X[:, 2]
    spec    = (maxscl * (1.0 - np.clip(frac_br, 0, 1))).astype(np.float32).reshape(-1, 1)
    return np.hstack([X, spec]).astype(np.float32)


def train_binary_decomposed(X_tr, y_tr, n_trees):
    cls = (y_tr > TAU).astype(np.int32)
    counts = np.bincount(cls, minlength=2)
    log(f"  class counts: no_boost={counts[0]:,}  boost={counts[1]:,}")

    log(f"  training binary classifier ({n_trees} trees)...")
    t0 = time.time()
    clf = mkclf(n_trees).fit(X_tr, cls, verbose=False)
    log(f"    done {time.time()-t0:.1f}s")

    mask = cls == 1
    log(f"  training magnitude regressor on {mask.sum():,} boost samples...")
    t0 = time.time()
    reg = mkreg(n_trees).fit(X_tr[mask], y_tr[mask], verbose=False)
    log(f"    done {time.time()-t0:.1f}s")
    return clf, reg


def predict_gated(clf, reg, X):
    p = clf.predict_proba(X)[:, 1].astype(np.float32)
    mag = np.clip(reg.predict(X), 0, MAX_MAG).astype(np.float32)
    confident = (p >= CONF_HI) | (p <= CONF_LO)
    hard = np.where(p >= 0.5, mag, 0.0).astype(np.float32)
    soft = (p * mag).astype(np.float32)
    return np.where(confident, hard, soft).astype(np.float32), p, mag


def score(y, p):
    mae = float(np.abs(p - y).mean())
    corr = float(np.corrcoef(p, y)[0, 1]) if y.std() > 1e-9 else float("nan")
    bias = float((p - y).mean())
    # Decision accuracy (did we correctly flag boost vs no-boost?)
    decacc = float(((p > TAU) == (y > TAU)).mean())
    return mae, corr, bias, decacc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trees", type=int, default=400)
    ap.add_argument("--out-dir", default=str(Path.home() / "mnt" / "unplugged-rk3588"
                                             / "native" / "models_decomposed"))
    args = ap.parse_args()

    cache = Path.home() / "comparison_cache"
    log(f"Loading cache from {cache}...")
    tr = np.load(cache / "train.npz", allow_pickle=True)
    va = np.load(cache / "val.npz",   allow_pickle=True)
    X_tr = add_spec_sparsity(tr["X"])
    X_va = add_spec_sparsity(va["X"])
    y_tr = np.load(cache / "train_mc_target_v2.npy")
    y_va = np.load(cache / "val_mc_target_v2.npy")
    titles_va = va["titles"].astype(str)

    log(f"  X_train={X_tr.shape}  X_val={X_va.shape}  (89 features = 88 base + spec_sparsity)")
    log(f"  y_train mean={y_tr.mean():.4f}  y_val mean={y_va.mean():.4f}")

    # ---- Single-regressor baseline (reference)
    log("\n>>> SINGLE-REGRESSOR baseline...")
    t0 = time.time()
    single = mkreg(args.n_trees).fit(X_tr, y_tr, verbose=False)
    log(f"  done {time.time()-t0:.1f}s")
    y_pred_single = single.predict(X_va).astype(np.float32)

    # ---- Binary-decomposed head
    log("\n>>> BINARY-DECOMPOSED head...")
    clf, reg = train_binary_decomposed(X_tr, y_tr, args.n_trees)
    y_pred_gated, p_val, mag_val = predict_gated(clf, reg, X_va)

    # No-op baseline (predict dataset mean)
    mean_tr = float(y_tr.mean())
    mae_mean_noop = float(np.abs(y_va - mean_tr).mean())
    mae_zero_noop = float(np.abs(y_va).mean())

    mae_s, corr_s, bias_s, da_s = score(y_va, y_pred_single)
    mae_g, corr_g, bias_g, da_g = score(y_va, y_pred_gated)

    print("\n" + "=" * 90)
    print("VALIDATION — MC STRENGTH HEAD")
    print("=" * 90)
    print(f"\n  Target range: [0, 0.5]  TAU for binary classifier: {TAU}")
    print(f"  Dataset mean (train): {mean_tr:.4f}")
    print(f"  No-op baselines: predict 0    → MAE={mae_zero_noop:.5f}")
    print(f"                   predict mean → MAE={mae_mean_noop:.5f}\n")

    print(f"  {'Method':<36s} {'MAE':>8s} {'Corr':>7s} {'DecAcc%':>8s} {'Bias':>9s}")
    print("  " + "-" * 72)
    print(f"  {'single regressor (reference)':<36s} {mae_s:>8.5f} {corr_s:>+7.4f} "
          f"{da_s*100:>7.2f} {bias_s:>+9.5f}")
    print(f"  {'binary-decomposed (gated)':<36s} {mae_g:>8.5f} {corr_g:>+7.4f} "
          f"{da_g*100:>7.2f} {bias_g:>+9.5f}")
    print(f"  {'no-op (predict dataset mean)':<36s} {mae_mean_noop:>8.5f} {'—':>7s} "
          f"{'—':>8s} {'—':>9s}")

    # Per-class MAE
    print("\n  Per-class MAE (where does the decomposed model win?):")
    noboost_mask = y_va <= TAU
    boost_mask   = y_va >  TAU
    print(f"                        no-boost (n={noboost_mask.sum():,})      boost (n={boost_mask.sum():,})")
    print(f"                        MAE     pred_μ (true≈0)   MAE     pred_μ (true_μ={y_va[boost_mask].mean():.3f})")
    for name, p in [("single regressor", y_pred_single), ("decomposed gated", y_pred_gated)]:
        nb_mae = float(np.abs(p[noboost_mask] - y_va[noboost_mask]).mean())
        b_mae  = float(np.abs(p[boost_mask]   - y_va[boost_mask]).mean())
        nb_pm  = float(p[noboost_mask].mean())
        b_pm   = float(p[boost_mask].mean())
        print(f"    {name:<22s} {nb_mae:.5f}  {nb_pm:+.4f}         {b_mae:.5f}  {b_pm:+.4f}")

    # Classifier confusion
    cls_va  = (y_va > TAU).astype(np.int32)
    cls_pr  = (p_val >= 0.5).astype(np.int32)
    print(f"\n  Binary classifier accuracy = {accuracy_score(cls_va, cls_pr)*100:.2f}%")
    cm = confusion_matrix(cls_va, cls_pr, labels=[0, 1])
    for i, n in enumerate(["no_boost", "boost"]):
        print(f"    true={n:<9s} " + "  ".join(f"{v:>6,d}" for v in cm[i])
              + f"   (recall={cm[i,i]/max(1,cm[i].sum())*100:.1f}%)")

    # Top features
    imp = clf.feature_importances_
    top = np.argsort(imp)[-10:][::-1]
    print(f"\n  Top 10 features in classifier (89 total, spec_sparsity is index 88):")
    for i in top:
        tag = "   ← spec_sparsity engineered" if i == 88 else ""
        print(f"    feat_{i:<3d} importance = {imp[i]:.5f}{tag}")

    # Per-title predictions
    print(f"\n  Per-title mean predicted MC strength (val, gated):")
    rows = []
    for t in sorted(set(titles_va)):
        m = titles_va == t
        if m.sum() < 50: continue
        rows.append((t, m.sum(), float(y_pred_gated[m].mean()), float(y_va[m].mean())))
    rows.sort(key=lambda r: -r[2])
    print(f"    {'title':<30s} {'N':>6s}  {'pred mean':>10s}  {'true mean':>10s}  diff")
    for name, n, pm, tm in rows:
        d = pm - tm
        print(f"    {name:<30s} {n:>6,d}  {pm:>10.4f}  {tm:>10.4f}  {d:>+7.4f}")

    # Save the trained models
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pkl = out_dir / "xgb_mc_strength_decomposed.pkl"
    with open(pkl, "wb") as f:
        pickle.dump({"clf": clf, "reg": reg,
                     "tau": TAU, "max_mag": MAX_MAG,
                     "conf_hi": CONF_HI, "conf_lo": CONF_LO,
                     "n_features": X_tr.shape[1],
                     "val_mae": mae_g, "val_acc": da_g}, f)
    log(f"\nSaved to {pkl}")


if __name__ == "__main__":
    main()
