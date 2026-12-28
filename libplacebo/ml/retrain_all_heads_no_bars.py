"""
retrain_all_heads_no_bars.py — retrain all 4 decomposed heads with 86 clean features
=====================================================================================
Drops `top_bar_norm` (idx 85) and `bottom_bar_norm` (idx 86) from the feature
vector. All other 86 features retained. Trains all 4 heads (highlight, shadow,
gamma, mc_strength) and reports MAE / decision accuracy against the 88-feature
baseline from prior runs.

Produces .pkl files ready for export to .plxgb.
"""
import pickle, time
from pathlib import Path
import numpy as np, xgboost as xgb
from sklearn.metrics import accuracy_score

CRUSH, NEU, BOOST = 0, 1, 2
BAR_IDX = [85, 86]   # top_bar_norm, bottom_bar_norm


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def mkreg(n, d=6, lr=0.05):
    return xgb.XGBRegressor(tree_method="hist", device="cpu",
        n_estimators=n, max_depth=d, learning_rate=lr,
        subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42)

def mkclf3(n, d=6, lr=0.05):
    return xgb.XGBClassifier(tree_method="hist", device="cpu",
        objective="multi:softprob", num_class=3,
        n_estimators=n, max_depth=d, learning_rate=lr,
        subsample=0.85, colsample_bytree=0.80,
        random_state=42, eval_metric="mlogloss")

def mkclf2(n, d=6, lr=0.05):
    return xgb.XGBClassifier(tree_method="hist", device="cpu",
        objective="binary:logistic",
        n_estimators=n, max_depth=d, learning_rate=lr,
        subsample=0.85, colsample_bytree=0.80,
        random_state=42, eval_metric="logloss")


def drop_bars(X):
    """Remove top_bar_norm and bottom_bar_norm. Returns 86-feature matrix."""
    keep = np.setdiff1d(np.arange(X.shape[1]), BAR_IDX)
    return X[:, keep].astype(np.float32)

def add_spec_sparsity(X):
    """Engineered feature: maxscl × (1 − fraction_bright_pixels). Feature indices in the
    reduced matrix are still 0 (maxscl) and 2 (fraction_bright_pixels) — those are below bar positions."""
    maxscl  = X[:, 0]
    frac_br = X[:, 2]
    spec    = (maxscl * (1.0 - np.clip(frac_br, 0, 1))).astype(np.float32).reshape(-1, 1)
    return np.hstack([X, spec]).astype(np.float32)


# =================================================================
# HIGHLIGHT (3-class decomposed)
# =================================================================
def train_highlight(X_tr, y_tr, X_va, y_va, n_trees=200):
    log("\n>>> HIGHLIGHT (3-class, center=0, clip ±0.30/+0.50)")
    TAU = 0.02
    cls_tr = np.where(y_tr < -TAU, CRUSH, np.where(y_tr > TAU, BOOST, NEU)).astype(np.int32)
    clf = mkclf3(n_trees).fit(X_tr, cls_tr, verbose=False)
    mc_tr = cls_tr == CRUSH; mb_tr = cls_tr == BOOST
    reg_c = mkreg(n_trees).fit(X_tr[mc_tr], -y_tr[mc_tr], verbose=False)
    reg_b = mkreg(n_trees).fit(X_tr[mb_tr], y_tr[mb_tr], verbose=False)

    proba = clf.predict_proba(X_va)
    mc = np.clip(reg_c.predict(X_va), 0, 0.30)
    mb = np.clip(reg_b.predict(X_va), 0, 0.50)
    cls = np.argmax(proba, axis=1); mp = proba.max(axis=1)
    hard = np.where(cls==CRUSH, -mc, np.where(cls==BOOST, mb, 0.0)).astype(np.float32)
    soft = (proba[:,BOOST]*mb - proba[:,CRUSH]*mc).astype(np.float32)
    d = np.where(mp >= 0.55, hard, soft).astype(np.float32)
    y_pred = np.clip(d, -0.30, 0.50)

    mae = float(np.abs(y_pred - y_va).mean())
    dir_s = np.sign(np.where(np.abs(y_pred) < 0.005, 0, y_pred))
    true_s = np.sign(np.where(np.abs(y_va) < 0.005, 0, y_va))
    nt = true_s != 0
    da = float((dir_s[nt]==true_s[nt]).mean()) if nt.sum() else float('nan')
    return clf, reg_c, reg_b, mae, da


# =================================================================
# SHADOW (2-class decomposed)
# =================================================================
def train_shadow(X_tr, y_tr, X_va, y_va, n_trees=200):
    log("\n>>> SHADOW (2-class, hi=0.40)")
    TAU = 0.02
    cls_tr = (y_tr > TAU).astype(np.int32)
    clf = mkclf2(n_trees).fit(X_tr, cls_tr, verbose=False)
    m = cls_tr == 1
    reg = mkreg(n_trees).fit(X_tr[m], y_tr[m], verbose=False)

    p = clf.predict_proba(X_va)[:, 1].astype(np.float32)
    mag = np.clip(reg.predict(X_va), 0, 0.40).astype(np.float32)
    conf = (p >= 0.60) | (p <= 0.40)
    hard = np.where(p >= 0.5, mag, 0.0)
    soft = (p * mag)
    y_pred = np.where(conf, hard, soft).astype(np.float32)

    mae = float(np.abs(y_pred - y_va).mean())
    da  = float(((y_pred > TAU) == (y_va > TAU)).mean())
    return clf, reg, mae, da


# =================================================================
# GAMMA (3-class decomposed around center=1.0)
# =================================================================
def train_gamma(X_tr, y_tr, X_va, y_va, n_trees=200):
    log("\n>>> GAMMA (3-class, center=1.0, delta range ±0.5)")
    TAU = 0.02
    d_tr = y_tr - 1.0
    cls_tr = np.where(d_tr < -TAU, CRUSH, np.where(d_tr > TAU, BOOST, NEU)).astype(np.int32)
    clf = mkclf3(n_trees).fit(X_tr, cls_tr, verbose=False)
    mc_tr = cls_tr == CRUSH; mb_tr = cls_tr == BOOST
    reg_c = mkreg(n_trees).fit(X_tr[mc_tr], -d_tr[mc_tr], verbose=False)
    reg_b = mkreg(n_trees).fit(X_tr[mb_tr], d_tr[mb_tr], verbose=False)

    proba = clf.predict_proba(X_va)
    mc = np.clip(reg_c.predict(X_va), 0, 0.5)
    mb = np.clip(reg_b.predict(X_va), 0, 0.5)
    cls = np.argmax(proba, axis=1); mp = proba.max(axis=1)
    hard = np.where(cls==CRUSH, -mc, np.where(cls==BOOST, mb, 0.0)).astype(np.float32)
    soft = (proba[:,BOOST]*mb - proba[:,CRUSH]*mc).astype(np.float32)
    d = np.where(mp >= 0.55, hard, soft).astype(np.float32)
    y_pred = np.clip(1.0 + d, 0.5, 1.5)

    mae = float(np.abs(y_pred - y_va).mean())
    d_t = y_va - 1.0; d_p = y_pred - 1.0
    dir_s = np.sign(np.where(np.abs(d_p) < 0.005, 0, d_p))
    true_s = np.sign(np.where(np.abs(d_t) < 0.005, 0, d_t))
    nt = true_s != 0
    da = float((dir_s[nt]==true_s[nt]).mean()) if nt.sum() else float('nan')
    return clf, reg_c, reg_b, mae, da


# =================================================================
# MC STRENGTH (2-class decomposed, uses 87 features = 86 + spec_sparsity)
# =================================================================
def train_mc(X_tr_spec, y_tr, X_va_spec, y_va, n_trees=200):
    log("\n>>> MC STRENGTH (2-class, hi=0.50, with spec_sparsity feature)")
    TAU = 0.05
    cls_tr = (y_tr > TAU).astype(np.int32)
    clf = mkclf2(n_trees).fit(X_tr_spec, cls_tr, verbose=False)
    m = cls_tr == 1
    reg = mkreg(n_trees).fit(X_tr_spec[m], y_tr[m], verbose=False)

    p = clf.predict_proba(X_va_spec)[:, 1].astype(np.float32)
    mag = np.clip(reg.predict(X_va_spec), 0, 0.50).astype(np.float32)
    conf = (p >= 0.60) | (p <= 0.40)
    hard = np.where(p >= 0.5, mag, 0.0)
    soft = (p * mag)
    y_pred = np.where(conf, hard, soft).astype(np.float32)

    mae = float(np.abs(y_pred - y_va).mean())
    da  = float(((y_pred > TAU) == (y_va > TAU)).mean())
    return clf, reg, mae, da


# Prior baselines (from the comparison report, trained with top_bar features at 200 trees)
BASELINES_WITH_BARS = {
    "highlight": (0.12418, 0.7519),
    "shadow"   : (0.02490, 0.7345),
    "gamma"    : (0.12945, 0.8822),
    "mc"       : (0.09192, 0.8141),   # from the latest mc_strength run
}


def main():
    cache = Path.home() / "comparison_cache"
    log(f"Loading cache from {cache}...")
    tr = np.load(cache / "train.npz", allow_pickle=True)
    va = np.load(cache / "val.npz",   allow_pickle=True)
    X_tr_full = tr["X"]; X_va_full = va["X"]

    # Drop bar features: 88 → 86
    X_tr = drop_bars(X_tr_full)
    X_va = drop_bars(X_va_full)
    log(f"  features before: {X_tr_full.shape[1]}  after dropping bars: {X_tr.shape[1]}")

    # For MC head: add spec_sparsity → 87 features
    X_tr_spec = add_spec_sparsity(X_tr)
    X_va_spec = add_spec_sparsity(X_va)

    y_hi_tr = tr["y_hi"]; y_hi_va = va["y_hi"]
    y_sh_tr = tr["y_sh"]; y_sh_va = va["y_sh"]
    y_g_tr  = tr["y_g"];  y_g_va  = va["y_g"]
    y_mc_tr = np.load(cache / "train_mc_target_v2.npy")
    y_mc_va = np.load(cache / "val_mc_target_v2.npy")

    # Train each head
    clf_h, rc_h, rb_h, mae_h, da_h = train_highlight(X_tr, y_hi_tr, X_va, y_hi_va)
    clf_s, reg_s,        mae_s, da_s = train_shadow (X_tr, y_sh_tr, X_va, y_sh_va)
    clf_g, rc_g, rb_g, mae_g, da_g = train_gamma   (X_tr, y_g_tr,  X_va, y_g_va)
    clf_m, reg_m,        mae_m, da_m = train_mc    (X_tr_spec, y_mc_tr, X_va_spec, y_mc_va)

    # Report
    print("\n" + "=" * 90)
    print("BEFORE / AFTER — 88-feature baseline vs 86-feature (no-bar) retrain")
    print("=" * 90)
    print(f"  {'Head':<12s} {'Baseline MAE':>14s} {'No-bar MAE':>12s} {'Δ MAE':>10s}  "
          f"{'Base DecAcc':>12s} {'No-bar DecAcc':>14s}")
    print("  " + "-" * 82)
    for name, (bmae, bda), (nmae, nda) in [
        ("highlight", BASELINES_WITH_BARS["highlight"], (mae_h, da_h)),
        ("shadow",    BASELINES_WITH_BARS["shadow"],    (mae_s, da_s)),
        ("gamma",     BASELINES_WITH_BARS["gamma"],     (mae_g, da_g)),
        ("mc",        BASELINES_WITH_BARS["mc"],        (mae_m, da_m)),
    ]:
        d_mae = nmae - bmae
        pct = (d_mae / bmae) * 100
        print(f"  {name:<12s} {bmae:>14.5f} {nmae:>12.5f} {d_mae:>+8.5f} ({pct:+5.1f}%)  "
              f"{bda*100:>10.2f}% {nda*100:>12.2f}%")

    # Save models
    out = Path.home() / "mnt" / "unplugged-rk3588" / "native" / "models_decomposed_86"
    out.mkdir(parents=True, exist_ok=True)
    for fname, obj in [
        ("highlight_decomp.pkl",   {"clf": clf_h, "reg_c": rc_h, "reg_b": rb_h,
                                    "tau": 0.02, "center": 0.0, "lo": -0.30, "hi": 0.50,
                                    "n_features": 86, "type": "3class"}),
        ("shadow_decomp.pkl",      {"clf": clf_s, "reg": reg_s,
                                    "tau": 0.02, "hi": 0.40,
                                    "n_features": 86, "type": "2class"}),
        ("gamma_decomp.pkl",       {"clf": clf_g, "reg_c": rc_g, "reg_b": rb_g,
                                    "tau": 0.02, "center": 1.0, "lo": -0.5, "hi": 0.5,
                                    "n_features": 86, "type": "3class"}),
        ("mc_strength_decomp.pkl", {"clf": clf_m, "reg": reg_m,
                                    "tau": 0.05, "hi": 0.50,
                                    "n_features": 87, "type": "2class",
                                    "extra_feature": "spec_sparsity"}),
    ]:
        with open(out / fname, "wb") as f:
            pickle.dump(obj, f)
        log(f"  saved {out / fname}")


if __name__ == "__main__":
    main()
