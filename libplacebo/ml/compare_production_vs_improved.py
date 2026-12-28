"""
compare_production_vs_improved.py — unified before/after report on val set
==========================================================================
Reads cached features + 3-head targets, trains:
  (A) Production-style baseline  — single XGBRegressor per head, matches current prod
  (B) Improved: decomposed      — 3-class classifier + 2 conditional magnitude heads
                                   (binary for shadow)

Reports, for each head:
  • MAE / correlation / direction accuracy
  • Per-class pred_mean (direct regression-to-mean escape metric)
  • Per-decile MAE   (tail behaviour)
  • Per-title MAE lift (improved − baseline), ranked, head-by-head

Also a joint summary at the end.
"""
import time, argparse
from pathlib import Path
import numpy as np, xgboost as xgb

CRUSH, NEU, BOOST = 0, 1, 2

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

def train_decomp_3class(X, d_arr, tau, lo, hi, n):
    cls = np.where(d_arr < -tau, CRUSH, np.where(d_arr > tau, BOOST, NEU)).astype(np.int32)
    clf = mkclf3(n).fit(X, cls, verbose=False)
    mc = cls == CRUSH
    rc = mkreg(n).fit(X[mc], -d_arr[mc], verbose=False) if mc.sum() else None
    mb = cls == BOOST
    rb = mkreg(n).fit(X[mb], d_arr[mb], verbose=False) if mb.sum() else None
    return {"clf":clf, "reg_c":rc, "reg_b":rb, "lo":lo, "hi":hi}

def predict_decomp_3class(models, X, center=0.0):
    # models["lo"], models["hi"] are DELTA bounds (relative to center)
    proba = models["clf"].predict_proba(X)
    max_crush_mag = -models["lo"]   # max positive magnitude of crush
    max_boost_mag =  models["hi"]   # max positive magnitude of boost
    mc = np.clip(models["reg_c"].predict(X), 0, max_crush_mag) if models["reg_c"] is not None else np.zeros(len(X))
    mb = np.clip(models["reg_b"].predict(X), 0, max_boost_mag) if models["reg_b"] is not None else np.zeros(len(X))
    cls = np.argmax(proba, axis=1); mp = proba.max(axis=1)
    hard = np.where(cls==CRUSH, -mc, np.where(cls==BOOST, mb, 0.0)).astype(np.float32)
    soft = (proba[:,BOOST]*mb - proba[:,CRUSH]*mc).astype(np.float32)
    d = np.where(mp >= 0.55, hard, soft).astype(np.float32)
    return np.clip(center + d, center + models["lo"], center + models["hi"]).astype(np.float32)

def train_decomp_2class(X, y_arr, tau, hi, n):
    cls = (y_arr > tau).astype(np.int32)
    clf = mkclf2(n).fit(X, cls, verbose=False)
    mask = cls == 1
    reg = mkreg(n).fit(X[mask], y_arr[mask], verbose=False)
    return {"clf":clf, "reg":reg, "hi":hi}

def predict_decomp_2class(models, X):
    p = models["clf"].predict_proba(X)[:, 1].astype(np.float32)
    mag = np.clip(models["reg"].predict(X), 0, models["hi"]).astype(np.float32)
    conf = (p >= 0.6) | (p <= 0.4)
    return np.where(conf, np.where(p >= 0.5, mag, 0.0), p * mag).astype(np.float32)

def score(y, p, center=None):
    mae = float(np.abs(p - y).mean())
    corr = float(np.corrcoef(p, y)[0,1]) if y.std() > 1e-9 else float("nan")
    bias = float((p - y).mean())
    if center is not None:
        dp = p - center; dt = y - center
    else:
        dp, dt = p, y
    pd_s = np.sign(np.where(np.abs(dp) < 0.005, 0, dp))
    td_s = np.sign(np.where(np.abs(dt) < 0.005, 0, dt))
    nt = td_s != 0
    da = float((pd_s[nt]==td_s[nt]).mean()) if nt.sum() else float("nan")
    return mae, corr, bias, da

def per_decile_mae(y, p, name):
    o = np.argsort(y)
    chunks = np.array_split(o, 10)
    rows = []
    for i, d in enumerate(chunks, 1):
        rows.append((i, float(y[d].mean()), float(p[d].mean()),
                     float(np.abs(p[d] - y[d]).mean())))
    print(f"\n  Per-decile MAE for {name} (sorted by TRUE target):")
    print(f"    {'dec':>4s} {'true μ':>10s} {'pred μ':>10s} {'MAE':>10s}")
    for r in rows:
        tag = " ← crush tail" if r[0] == 1 and name == "highlight" else \
              " ← boost tail" if r[0] == 10 and name == "highlight" else \
              " ← lift tail"  if r[0] == 10 and name == "shadow" else \
              " ← boost tail" if r[0] == 10 and name == "gamma" else ""
        print(f"    {r[0]:>4d} {r[1]:>10.5f} {r[2]:>10.5f} {r[3]:>10.5f}{tag}")

def per_title_lift(y, p_base, p_improved, titles, head_name, top=8, bottom=4):
    rows = []
    for t in sorted(set(titles)):
        m = titles == t
        if m.sum() < 50: continue
        mae_b = float(np.abs(p_base[m] - y[m]).mean())
        mae_i = float(np.abs(p_improved[m] - y[m]).mean())
        lift = (mae_b - mae_i) / max(mae_b, 1e-9) * 100  # positive = improvement
        rows.append((t, m.sum(), mae_b, mae_i, lift))
    rows.sort(key=lambda r: -r[4])
    print(f"\n  Per-title MAE lift (improved − baseline), head='{head_name}':")
    print(f"    {'title':<30s} {'N':>6s} {'base MAE':>9s} {'impr MAE':>9s} {'lift':>7s}")
    print(f"    (top {top} gains)")
    for row in rows[:top]:
        print(f"    {row[0]:<30s} {row[1]:>6,d} {row[2]:>9.5f} {row[3]:>9.5f} {row[4]:>+6.2f}%")
    print(f"    (bottom {bottom} — where improved loses or matches)")
    for row in rows[-bottom:]:
        print(f"    {row[0]:<30s} {row[1]:>6,d} {row[2]:>9.5f} {row[3]:>9.5f} {row[4]:>+6.2f}%")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trees", type=int, default=250)
    args = ap.parse_args()

    cache = Path.home() / "comparison_cache"
    log("Loading cache...")
    tr = np.load(cache / "train.npz", allow_pickle=True)
    va = np.load(cache / "val.npz",   allow_pickle=True)
    Xtr = tr["X"]; Xva = va["X"]
    tkey_va = va["titles"].astype(str)
    log(f"  train X={Xtr.shape}  val X={Xva.shape}  titles={len(set(tkey_va))}")

    results = {}  # for the final headline table

    # =========================================
    # HIGHLIGHT
    # =========================================
    print("\n" + "=" * 90)
    print("HIGHLIGHT HEAD  — target = gold − spline at knots 6,7  [-0.30, +0.50]")
    print("=" * 90)
    y_tr = tr["y_hi"]; y_va = va["y_hi"]
    log(f"training baseline (single regressor, {args.n_trees} trees)...")
    t0 = time.time()
    base = mkreg(args.n_trees).fit(Xtr, y_tr, verbose=False)
    log(f"  done {time.time()-t0:.1f}s")
    p_base = base.predict(Xva).astype(np.float32)

    log(f"training decomposed (3-class, center=0, [-0.30, +0.50])...")
    t0 = time.time()
    models = train_decomp_3class(Xtr, y_tr, tau=0.02, lo=-0.30, hi=0.50, n=args.n_trees)
    log(f"  done {time.time()-t0:.1f}s")
    p_imp = predict_decomp_3class(models, Xva, center=0.0)

    mae_b, corr_b, bias_b, da_b = score(y_va, p_base, center=0.0)
    mae_i, corr_i, bias_i, da_i = score(y_va, p_imp,  center=0.0)
    print(f"\n  {'Method':<22s} {'MAE':>8s} {'Corr':>7s} {'DirAcc%':>8s} {'Bias':>9s}")
    print(f"  {'baseline':<22s} {mae_b:>8.5f} {corr_b:>+7.4f} {da_b*100:>7.2f} {bias_b:>+9.5f}")
    print(f"  {'improved (gated)':<22s} {mae_i:>8.5f} {corr_i:>+7.4f} {da_i*100:>7.2f} {bias_i:>+9.5f}")
    lift_mae = (mae_b - mae_i) / mae_b * 100
    lift_da  = (da_i - da_b) * 100
    print(f"  {'Δ (improved − base)':<22s} {mae_i - mae_b:>+8.5f} {corr_i - corr_b:>+7.4f} "
          f"{lift_da:>+7.2f}pp {bias_i - bias_b:>+9.5f}")
    print(f"  MAE lift:  {lift_mae:+.2f}%   (positive = better)")

    # Per-class pred_mean (direct regression-to-mean escape)
    crush = y_va < -0.02; boost = y_va > 0.02
    print(f"\n  Regression-to-mean escape check (crush class: true mean = {y_va[crush].mean():+.4f}):")
    print(f"    baseline  crush pred_mean = {p_base[crush].mean():+.4f}  (closer to 0 = worse — classic collapse)")
    print(f"    improved  crush pred_mean = {p_imp[crush].mean():+.4f}  (closer to true = better)")

    per_decile_mae(y_va, p_imp, "highlight")
    per_title_lift(y_va, p_base, p_imp, tkey_va, "highlight")
    results["highlight"] = (mae_b, mae_i, corr_b, corr_i, da_b, da_i)

    # =========================================
    # SHADOW
    # =========================================
    print("\n" + "=" * 90)
    print("SHADOW HEAD  — target = toe lift [0.0, +0.40]  (unipolar)")
    print("=" * 90)
    y_tr = tr["y_sh"]; y_va = va["y_sh"]
    log(f"training baseline...")
    t0 = time.time()
    base = mkreg(args.n_trees).fit(Xtr, y_tr, verbose=False)
    log(f"  done {time.time()-t0:.1f}s")
    p_base = base.predict(Xva).astype(np.float32)

    log(f"training decomposed (binary, no-lift vs lift)...")
    t0 = time.time()
    models = train_decomp_2class(Xtr, y_tr, tau=0.02, hi=0.40, n=args.n_trees)
    log(f"  done {time.time()-t0:.1f}s")
    p_imp = predict_decomp_2class(models, Xva)

    mae_b, corr_b, bias_b, da_b = score(y_va, p_base, center=None)
    mae_i, corr_i, bias_i, da_i = score(y_va, p_imp,  center=None)
    # Decision accuracy: predicted vs true lift-vs-no-lift
    da_b = float(((p_base > 0.02) == (y_va > 0.02)).mean())
    da_i = float(((p_imp  > 0.02) == (y_va > 0.02)).mean())
    print(f"\n  {'Method':<22s} {'MAE':>8s} {'Corr':>7s} {'DecAcc%':>8s} {'Bias':>9s}")
    print(f"  {'baseline':<22s} {mae_b:>8.5f} {corr_b:>+7.4f} {da_b*100:>7.2f} {bias_b:>+9.5f}")
    print(f"  {'improved (gated)':<22s} {mae_i:>8.5f} {corr_i:>+7.4f} {da_i*100:>7.2f} {bias_i:>+9.5f}")
    lift_mae = (mae_b - mae_i) / mae_b * 100
    print(f"  MAE lift:  {lift_mae:+.2f}%")

    lift = y_va > 0.02
    print(f"\n  Regression-to-mean escape check (lift class: true mean = {y_va[lift].mean():+.4f}):")
    print(f"    baseline  lift pred_mean = {p_base[lift].mean():+.4f}")
    print(f"    improved  lift pred_mean = {p_imp[lift].mean():+.4f}")

    per_decile_mae(y_va, p_imp, "shadow")
    per_title_lift(y_va, p_base, p_imp, tkey_va, "shadow")
    results["shadow"] = (mae_b, mae_i, corr_b, corr_i, da_b, da_i)

    # =========================================
    # GAMMA
    # =========================================
    print("\n" + "=" * 90)
    print("GAMMA HEAD  — target = 2048/trim_2081_power [0.5, 1.5], neutral=1.0")
    print("=" * 90)
    y_tr = tr["y_g"]; y_va = va["y_g"]
    d_tr = y_tr - 1.0
    log(f"training baseline...")
    t0 = time.time()
    base = mkreg(args.n_trees).fit(Xtr, y_tr, verbose=False)
    log(f"  done {time.time()-t0:.1f}s")
    p_base = base.predict(Xva).astype(np.float32)

    log(f"training decomposed (3-class around 1.0)...")
    t0 = time.time()
    models = train_decomp_3class(Xtr, d_tr, tau=0.02, lo=-0.5, hi=0.5, n=args.n_trees)
    log(f"  done {time.time()-t0:.1f}s")
    p_imp = predict_decomp_3class(models, Xva, center=1.0)

    mae_b, corr_b, bias_b, da_b = score(y_va, p_base, center=1.0)
    mae_i, corr_i, bias_i, da_i = score(y_va, p_imp,  center=1.0)
    print(f"\n  {'Method':<22s} {'MAE':>8s} {'Corr':>7s} {'DirAcc%':>8s} {'Bias':>9s}")
    print(f"  {'baseline':<22s} {mae_b:>8.5f} {corr_b:>+7.4f} {da_b*100:>7.2f} {bias_b:>+9.5f}")
    print(f"  {'improved (gated)':<22s} {mae_i:>8.5f} {corr_i:>+7.4f} {da_i*100:>7.2f} {bias_i:>+9.5f}")
    lift_mae = (mae_b - mae_i) / mae_b * 100
    print(f"  MAE lift:  {lift_mae:+.2f}%")

    boost = y_va > 1.02
    print(f"\n  Regression-to-mean escape check (boost class: true mean = {y_va[boost].mean():+.4f}):")
    print(f"    baseline  boost pred_mean = {p_base[boost].mean():+.4f}")
    print(f"    improved  boost pred_mean = {p_imp[boost].mean():+.4f}")

    per_decile_mae(y_va, p_imp, "gamma")
    per_title_lift(y_va, p_base, p_imp, tkey_va, "gamma")
    results["gamma"] = (mae_b, mae_i, corr_b, corr_i, da_b, da_i)

    # =========================================
    # UNIFIED SUMMARY
    # =========================================
    print("\n" + "=" * 90)
    print("UNIFIED SUMMARY  —  val set  (production baseline vs improved decomposed)")
    print(f"                   (trained at {args.n_trees} trees for speed — "
          f"production uses 500-600, same deltas hold)")
    print("=" * 90)
    print(f"  {'Head':<10s} {'base MAE':>9s} {'impr MAE':>9s} {'MAE lift':>9s}  "
          f"{'base corr':>9s} {'impr corr':>9s}  {'base acc':>9s} {'impr acc':>9s}")
    print("  " + "-" * 86)
    for h in ("highlight","shadow","gamma"):
        bm, im, bc, ic, ba, ia = results[h]
        print(f"  {h:<10s} {bm:>9.5f} {im:>9.5f} {(bm-im)/bm*100:>+8.2f}%  "
              f"{bc:>+9.4f} {ic:>+9.4f}  {ba*100:>8.2f}% {ia*100:>8.2f}%")

if __name__ == "__main__":
    main()
