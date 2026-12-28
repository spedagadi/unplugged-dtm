"""
train_gamma_nits_from_cache.py — Trains B (stacked single) and C (stacked decomposed)
from the pre-cached npz, then compares them per-target.  Fits in 45s.
Compares against Baseline A (decomposed on 2081 only) by just re-training on
the cached single2081 slice — cheap since it's 110k rows.
"""
import time, argparse
from pathlib import Path
import numpy as np, xgboost as xgb

NEUTRAL = 1.0
TAU     = 0.02
CRUSH, NEU, BOOST = 0, 1, 2

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def mkreg(n, d=6, lr=0.05):
    return xgb.XGBRegressor(tree_method="hist", device="cpu",
        n_estimators=n, max_depth=d, learning_rate=lr,
        subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42)

def mkclf(n, d=6, lr=0.05):
    return xgb.XGBClassifier(tree_method="hist", device="cpu",
        objective="multi:softprob", num_class=3,
        n_estimators=n, max_depth=d, learning_rate=lr,
        subsample=0.85, colsample_bytree=0.80,
        random_state=42, eval_metric="mlogloss")

def train_decomposed(X, d_arr, n_clf=300, n_mag=300):
    cls = np.where(d_arr < -TAU, CRUSH, np.where(d_arr > TAU, BOOST, NEU)).astype(np.int32)
    counts = np.bincount(cls, minlength=3)
    log(f"    classes: crush={counts[0]:,}  neu={counts[1]:,}  boost={counts[2]:,}")

    log(f"    training classifier ({n_clf} trees) ...")
    t0 = time.time()
    clf = mkclf(n_clf).fit(X, cls, verbose=False)
    log(f"      done in {time.time()-t0:.1f}s")

    mc = cls == CRUSH
    log(f"    training crush regressor ({mc.sum():,} samples) ...")
    t0 = time.time()
    reg_c = mkreg(n_mag).fit(X[mc], -d_arr[mc], verbose=False)
    log(f"      done in {time.time()-t0:.1f}s")

    mb = cls == BOOST
    log(f"    training boost regressor ({mb.sum():,} samples) ...")
    t0 = time.time()
    reg_b = mkreg(n_mag).fit(X[mb], d_arr[mb], verbose=False)
    log(f"      done in {time.time()-t0:.1f}s")
    return {"clf":clf, "reg_c":reg_c, "reg_b":reg_b}

def predict_gated(models, X):
    proba = models["clf"].predict_proba(X)
    mc = np.clip(models["reg_c"].predict(X), 0, 0.5)
    mb = np.clip(models["reg_b"].predict(X), 0, 0.5)
    cls = np.argmax(proba, axis=1)
    hard = np.where(cls==CRUSH, -mc, np.where(cls==BOOST, mb, 0.0)).astype(np.float32)
    soft = (proba[:,BOOST]*mb - proba[:,CRUSH]*mc).astype(np.float32)
    d = np.where(proba.max(axis=1) >= 0.55, hard, soft).astype(np.float32)
    return np.clip(NEUTRAL + d, 0.5, 1.5).astype(np.float32)

def score(y_t, y_p):
    mae = float(np.abs(y_p - y_t).mean())
    if y_t.std() > 1e-9:
        corr = float(np.corrcoef(y_p, y_t)[0,1])
    else:
        corr = float("nan")
    bias = float((y_p - y_t).mean())
    dt = y_t - NEUTRAL; dp = y_p - NEUTRAL
    pd_s = np.sign(np.where(np.abs(dp) < 0.005, 0, dp))
    td_s = np.sign(np.where(np.abs(dt) < 0.005, 0, dt))
    nt = td_s != 0
    da = float((pd_s[nt]==td_s[nt]).mean()) if nt.sum() else float("nan")
    return mae, corr, bias, da

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-clf", type=int, default=300)
    ap.add_argument("--n-mag", type=int, default=300)
    args = ap.parse_args()

    cache = Path.home() / "gamma_cache"
    log("Loading cached arrays...")
    tr1 = np.load(cache / "train_single2081.npz")
    va1 = np.load(cache / "val_single2081.npz")
    trS = np.load(cache / "train_stacked.npz", allow_pickle=True)
    vaS = np.load(cache / "val_stacked.npz", allow_pickle=True)
    X_tr1, y_tr1 = tr1["X"], tr1["y"]
    X_va1, y_va1 = va1["X"], va1["y"]
    X_trS, y_trS, tkey_trS = trS["X"], trS["y"], trS["tkey"].astype(str)
    X_vaS, y_vaS, tkey_vaS = vaS["X"], vaS["y"], vaS["tkey"].astype(str)
    log(f"  single-2081 train={X_tr1.shape}  val={X_va1.shape}")
    log(f"  stacked     train={X_trS.shape}  val={X_vaS.shape}")

    # ---- A) Baseline: decomposed on single-target 2081
    log("\n>>> A) Baseline: DECOMPOSED on single-target trim_2081")
    mA = train_decomposed(X_tr1, y_tr1 - NEUTRAL, n_clf=args.n_clf, n_mag=args.n_mag)
    y_pA = predict_gated(mA, X_va1)
    mae_A, corr_A, bias_A, dir_A = score(y_va1, y_pA)
    log(f"  val-2081 MAE={mae_A:.5f}  corr={corr_A:+.4f}  dir_acc={dir_A*100:.1f}%  bias={bias_A:+.5f}")

    # ---- B) Stacked single regressor
    log("\n>>> B) STACKED single regressor + target_nits feature")
    t0 = time.time()
    regB = mkreg(args.n_clf).fit(X_trS, y_trS, verbose=False)
    log(f"  trained in {time.time()-t0:.1f}s")
    y_pB = regB.predict(X_vaS).astype(np.float32)

    # ---- C) Stacked decomposed
    log("\n>>> C) STACKED decomposed + target_nits feature")
    mC = train_decomposed(X_trS, y_trS - NEUTRAL, n_clf=args.n_clf, n_mag=args.n_mag)
    y_pC = predict_gated(mC, X_vaS)

    # ---- Per-target reporting
    print("\n" + "=" * 90)
    print(f"GAMMA PER-TARGET VALIDATION (n_clf={args.n_clf}, n_mag={args.n_mag})")
    print("=" * 90)
    print(f"  {'Model':<34s} {'target':>8s} {'N':>9s} {'MAE':>9s} {'Corr':>7s} {'DirAcc%':>8s} {'Bias':>9s}")
    print("  " + "-" * 86)

    # Baseline A (only eval on val-2081)
    print(f"  {'A) decomp, 2081-only train':<34s} {'2081':>8s} {len(y_va1):>9,d} "
          f"{mae_A:>9.5f} {corr_A:>+7.4f} {dir_A*100:>7.2f} {bias_A:>+9.5f}")

    for tkey in ("2081","2851","3079"):
        m = tkey_vaS == tkey
        if not m.sum(): continue
        for name, y_pred_all in [("B) stacked single + nits",  y_pB),
                                  ("C) stacked decomp + nits",  y_pC)]:
            mae, corr, bias, da = score(y_vaS[m], y_pred_all[m])
            print(f"  {name:<34s} {tkey:>8s} {m.sum():>9,d} "
                  f"{mae:>9.5f} {corr:>+7.4f} {da*100:>7.2f} {bias:>+9.5f}")

    # Pooled
    print("  " + "-" * 86)
    for name, y_pred_all in [("B) pooled (all 3 targets)",  y_pB),
                              ("C) pooled (all 3 targets)",  y_pC)]:
        mae, corr, bias, da = score(y_vaS, y_pred_all)
        print(f"  {name:<34s} {'ALL':>8s} {len(y_vaS):>9,d} "
              f"{mae:>9.5f} {corr:>+7.4f} {da*100:>7.2f} {bias:>+9.5f}")

    # Headline on val-2081 vs baseline A
    print("\n" + "=" * 90)
    print("HEADLINE ON val-2081 (apples-to-apples with current production surrogate)")
    print("=" * 90)
    m = tkey_vaS == "2081"
    maeB,corrB,biasB,daB = score(y_vaS[m], y_pB[m])
    maeC,corrC,biasC,daC = score(y_vaS[m], y_pC[m])
    print(f"  {'Method':<36s} {'MAE':>9s} {'Corr':>7s} {'DirAcc%':>8s} {'Bias':>9s}")
    print("  " + "-" * 72)
    print(f"  {'A) decomp 2081-only (baseline)':<36s} {mae_A:>9.5f} {corr_A:>+7.4f} {dir_A*100:>7.2f} {bias_A:>+9.5f}")
    print(f"  {'B) stacked single + nits':<36s} {maeB:>9.5f} {corrB:>+7.4f} {daB*100:>7.2f} {biasB:>+9.5f}")
    print(f"  {'C) stacked decomp + nits':<36s} {maeC:>9.5f} {corrC:>+7.4f} {daC*100:>7.2f} {biasC:>+9.5f}")
    print(f"\n  Δ MAE (C vs A): {(maeC - mae_A):+.5f}  ({(maeC/mae_A - 1)*100:+.2f}%)")
    print(f"  Δ DirAcc (C vs A): {(daC - dir_A)*100:+.2f}pp")

    # Feature importance: is target_nits_pq actually used?
    imp = mC["clf"].feature_importances_
    # feature 88 is target_nits_pq
    rank = int((imp > imp[88]).sum()) + 1
    print(f"\n  target_nits_pq importance = {imp[88]:.5f}  (rank {rank}/{len(imp)} in classifier)")

if __name__ == "__main__":
    main()
