"""
leakage_diagnostic_and_retrain.py — find title-ID-leaking features, retrain MC head without them
=================================================================================================
Part 1: measure within-title vs between-title variance for each of 88 features.
        Features with high between/total ratio are title-ID proxies (shortcut risk).

Part 2: retrain MC strength head EXCLUDING top-leakiest features.
        Compare MAE / decision accuracy / per-title predictions to the baseline.

Then the user can decide which features to permanently drop from all heads.
"""
import time
from pathlib import Path
import numpy as np, xgboost as xgb
from sklearn.metrics import accuracy_score

TAU = 0.05
MAX_MAG = 0.50
CONF_HI = 0.60
CONF_LO = 0.40

# Human-readable feature names (matches cache build)
BASE_NAMES = ["maxscl", "average_maxrgb", "fraction_bright_pixels"] + [f"distrib_val_{i}" for i in range(3, 9)]
SAT_3X3_NAMES = (
    [f"zone_mean_3x3_r{r}_c{c}" for r in range(3) for c in range(3)]
    + [f"zone_max_3x3_r{r}_c{c}" for r in range(3) for c in range(3)]
)
SAT_5X5_NAMES = (
    [f"zone_mean_5x5_r{r}_c{c}" for r in range(5) for c in range(5)]
    + [f"zone_max_5x5_r{r}_c{c}" for r in range(5) for c in range(5)]
)
SPLINE_KM_NAMES = [f"spline_km_{i}" for i in range(8)]
FEATURE_NAMES = (
    BASE_NAMES + SAT_3X3_NAMES + SAT_5X5_NAMES + SPLINE_KM_NAMES
    + ["top_bar_norm", "bottom_bar_norm", "_compression_strength"]
)
assert len(FEATURE_NAMES) == 88, len(FEATURE_NAMES)


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def leakage_ratios(X, titles):
    """For each feature, compute between-title / (between + within) variance ratio."""
    unique_titles = np.unique(titles)
    T = len(unique_titles)
    ratios = np.zeros(X.shape[1], dtype=np.float32)
    within = np.zeros(X.shape[1], dtype=np.float32)
    between = np.zeros(X.shape[1], dtype=np.float32)

    for f in range(X.shape[1]):
        col = X[:, f]
        if col.std() < 1e-9:
            ratios[f] = 0.0
            continue
        # Within-title: average variance of col within each title
        within_vars = []
        title_means = []
        title_weights = []
        for t in unique_titles:
            m = titles == t
            if m.sum() < 2: continue
            within_vars.append(col[m].var())
            title_means.append(col[m].mean())
            title_weights.append(m.sum())
        within_var = np.average(within_vars, weights=title_weights)
        # Between-title: variance of per-title means
        between_var = np.average(np.array(title_means)**2, weights=title_weights) - \
                      np.average(title_means, weights=title_weights)**2
        total = within_var + between_var
        ratio = between_var / max(total, 1e-12)
        within[f]  = within_var
        between[f] = between_var
        ratios[f]  = ratio
    return ratios, within, between


def mkclf(n, d=6, lr=0.05):
    return xgb.XGBClassifier(tree_method="hist", device="cpu",
        objective="binary:logistic",
        n_estimators=n, max_depth=d, learning_rate=lr,
        subsample=0.85, colsample_bytree=0.80,
        random_state=42, eval_metric="logloss")

def mkreg(n, d=6, lr=0.05):
    return xgb.XGBRegressor(tree_method="hist", device="cpu",
        n_estimators=n, max_depth=d, learning_rate=lr,
        subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42)


def train_and_eval(X_tr, y_tr, X_va, y_va, titles_va, label, n_trees=300):
    cls_tr = (y_tr > TAU).astype(np.int32)
    clf = mkclf(n_trees).fit(X_tr, cls_tr, verbose=False)
    mask = cls_tr == 1
    reg = mkreg(n_trees).fit(X_tr[mask], y_tr[mask], verbose=False)

    # Gated predict
    p = clf.predict_proba(X_va)[:, 1].astype(np.float32)
    mag = np.clip(reg.predict(X_va), 0, MAX_MAG).astype(np.float32)
    confident = (p >= CONF_HI) | (p <= CONF_LO)
    hard = np.where(p >= 0.5, mag, 0.0).astype(np.float32)
    soft = (p * mag).astype(np.float32)
    y_pred = np.where(confident, hard, soft).astype(np.float32)

    mae = float(np.abs(y_pred - y_va).mean())
    decacc = float(((y_pred > TAU) == (y_va > TAU)).mean())
    corr = float(np.corrcoef(y_pred, y_va)[0, 1])

    cls_va = (y_va > TAU).astype(np.int32)
    cls_pr = (p >= 0.5).astype(np.int32)
    clf_acc = float(accuracy_score(cls_va, cls_pr))

    print(f"\n  {label:<50s}  MAE={mae:.5f}  corr={corr:+.3f}  "
          f"DecAcc={decacc*100:.1f}%  ClfAcc={clf_acc*100:.1f}%")

    # Top feature importances
    imp = clf.feature_importances_
    top = np.argsort(imp)[-8:][::-1]
    print(f"    Top 8 features: ", end="")
    print(", ".join([f"f{i}(imp={imp[i]:.3f})" for i in top]))

    return y_pred, imp


def main():
    cache = Path.home() / "comparison_cache"
    log("Loading cache...")
    tr = np.load(cache / "train.npz", allow_pickle=True)
    va = np.load(cache / "val.npz",   allow_pickle=True)
    X_tr = tr["X"]; X_va = va["X"]
    titles_tr = tr["titles"].astype(str)
    titles_va = va["titles"].astype(str)
    y_tr = np.load(cache / "train_mc_target_v2.npy")
    y_va = np.load(cache / "val_mc_target_v2.npy")
    log(f"  X_train={X_tr.shape}  X_val={X_va.shape}  titles(train)={len(set(titles_tr))}")

    # ---- Part 1: leakage diagnostic ----
    log("\nComputing per-feature between-title / total variance ratios on TRAIN...")
    t0 = time.time()
    ratios, within, between = leakage_ratios(X_tr, titles_tr)
    log(f"  done {time.time()-t0:.1f}s")

    # Rank features by leakage ratio (descending)
    order = np.argsort(-ratios)
    print("\n  === Top 15 LEAKIEST features (highest between-title variance share) ===")
    print(f"    {'rank':>4s}  {'idx':>3s}  {'name':<30s}  {'leakage':>7s}  {'within_std':>10s}  {'between_std':>11s}")
    for rank, f in enumerate(order[:15], 1):
        print(f"    {rank:>4d}  {f:>3d}  {FEATURE_NAMES[f]:<30s}  "
              f"{ratios[f]:>7.3f}  {np.sqrt(within[f]):>10.4f}  {np.sqrt(between[f]):>11.4f}")

    print("\n  === Bottom 10 CLEANEST features (lowest leakage, pure scene signal) ===")
    for rank, f in enumerate(order[-10:], 1):
        print(f"    bot{rank}  {f:>3d}  {FEATURE_NAMES[f]:<30s}  "
              f"{ratios[f]:>7.3f}  {np.sqrt(within[f]):>10.4f}  {np.sqrt(between[f]):>11.4f}")

    # ---- Part 2: retrain with different feature subsets ----
    print("\n" + "=" * 90)
    print("RETRAIN MC HEAD WITH REDUCED FEATURE SETS")
    print("=" * 90)

    print(f"\n  (A) Baseline: all 88 features")
    y_pred_A, imp_A = train_and_eval(X_tr, y_tr, X_va, y_va, titles_va,
                                      "all 88 features (baseline)")

    # Drop top 5 leakiest
    drop5 = order[:5]
    keep5 = np.setdiff1d(np.arange(88), drop5)
    print(f"\n  (B) Drop top-5 leakiest: {[FEATURE_NAMES[f] for f in drop5]}")
    y_pred_B, imp_B = train_and_eval(X_tr[:, keep5], y_tr, X_va[:, keep5], y_va, titles_va,
                                      "88 − 5 leakiest = 83 features")

    # Drop top 10
    drop10 = order[:10]
    keep10 = np.setdiff1d(np.arange(88), drop10)
    print(f"\n  (C) Drop top-10 leakiest: {[FEATURE_NAMES[f] for f in drop10]}")
    y_pred_C, imp_C = train_and_eval(X_tr[:, keep10], y_tr, X_va[:, keep10], y_va, titles_va,
                                      "88 − 10 leakiest = 78 features")

    # Drop all features with ratio > 0.5 (strong leakage)
    strong_leak_idx = np.where(ratios > 0.5)[0]
    keep_mod = np.setdiff1d(np.arange(88), strong_leak_idx)
    print(f"\n  (D) Drop all features with leakage > 0.5: {len(strong_leak_idx)} features")
    print(f"      drops: {[FEATURE_NAMES[f] for f in strong_leak_idx]}")
    y_pred_D, imp_D = train_and_eval(X_tr[:, keep_mod], y_tr, X_va[:, keep_mod], y_va, titles_va,
                                      f"88 − {len(strong_leak_idx)} ({len(keep_mod)} features kept)")

    # Specifically drop ONLY bar features
    bar_idx = [FEATURE_NAMES.index("top_bar_norm"), FEATURE_NAMES.index("bottom_bar_norm")]
    keep_nobar = np.setdiff1d(np.arange(88), bar_idx)
    print(f"\n  (E) Drop ONLY letterbox bar features (top_bar_norm, bottom_bar_norm)")
    y_pred_E, imp_E = train_and_eval(X_tr[:, keep_nobar], y_tr, X_va[:, keep_nobar], y_va, titles_va,
                                      "88 − 2 bar features = 86 features")

    # ---- Per-title comparison for the two most-interesting runs (A vs E, A vs C) ----
    print("\n" + "=" * 90)
    print("PER-TITLE PREDICTION DELTAS (baseline A  vs  no-bar E  vs  top-10-dropped C)")
    print("=" * 90)
    print(f"  {'title':<30s} {'N':>6s}  {'true':>7s}  {'A(all)':>7s}  {'E(nobar)':>9s}  {'C(-10)':>7s}")
    rows = []
    for t in sorted(set(titles_va)):
        m = titles_va == t
        if m.sum() < 50: continue
        rows.append((t, m.sum(), float(y_va[m].mean()),
                     float(y_pred_A[m].mean()),
                     float(y_pred_E[m].mean()),
                     float(y_pred_C[m].mean())))
    rows.sort(key=lambda r: -r[2])
    for name, n, tm, A, E, C in rows:
        print(f"  {name:<30s} {n:>6,d}  {tm:>7.4f}  {A:>7.4f}  {E:>9.4f}  {C:>7.4f}")


if __name__ == "__main__":
    main()
