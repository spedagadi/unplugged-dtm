"""
depth_preservation_full.py — FINAL perceived-depth comparison
===============================================================
Four pipelines evaluated on the same val set using the source-preservation
ratio (output_zone_std / source_zone_std):

  1. SPLINE               — libplacebo peak/avg-driven (current fallback)
  2. BASELINE ML          — single-regressor H/S/G heads (current production)
  3. IMPROVED ML          — decomposed H/S/G (gated) heads (our new work)
  4. GOLD DV              — colourist's authored curve (ceiling of intent)

For each pipeline, we construct the per-scene tonemap curve, apply it to the
25 zone means, compute std, then preservation = std / source_std.

Reports:
  - Overall mean / median / p10 / p90 preservation ratio
  - Brightness-correlation of depth loss (the key finding for low-nit depth)
  - Per-decile source-brightness breakdown
  - Per-title breakdown
"""
import time
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb

CRUSH, NEU, BOOST = 0, 1, 2
N_PTS = 256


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

# ---------------- Decomposed predict (3-class and 2-class) ----------------
def train_decomp_3class(X, d_arr, tau, lo, hi, n):
    cls = np.where(d_arr < -tau, CRUSH, np.where(d_arr > tau, BOOST, NEU)).astype(np.int32)
    clf = mkclf3(n).fit(X, cls, verbose=False)
    mc = cls == CRUSH
    rc = mkreg(n).fit(X[mc], -d_arr[mc], verbose=False) if mc.sum() else None
    mb = cls == BOOST
    rb = mkreg(n).fit(X[mb], d_arr[mb], verbose=False) if mb.sum() else None
    return {"clf":clf, "reg_c":rc, "reg_b":rb, "lo":lo, "hi":hi}

def predict_decomp_3class(models, X, center=0.0):
    proba = models["clf"].predict_proba(X)
    max_c = -models["lo"]; max_b = models["hi"]
    mc = np.clip(models["reg_c"].predict(X), 0, max_c) if models["reg_c"] is not None else np.zeros(len(X))
    mb = np.clip(models["reg_b"].predict(X), 0, max_b) if models["reg_b"] is not None else np.zeros(len(X))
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

# ---------------- Curve construction from head predictions ----------------
def apply_adjustments_to_curve(spline_y, shadow_lift, gamma, highlight_delta):
    """
    Apply per-scene head predictions as regional modifications to the 256-pt
    spline baseline. Same logic as the original depth_preservation_metric.py's
    approximate_ml_curve_from_spline.
    """
    N = len(spline_y)
    xs = np.linspace(0.0, 1.0, N_PTS, dtype=np.float32)
    out = spline_y.copy().astype(np.float32)

    # Shadow: x < 2/7
    shadow_mask = xs < (2.0/7.0)
    taper = np.clip(1.0 - xs / (2.0/7.0), 0.0, 1.0)
    out[:, shadow_mask] += (shadow_lift[:, None] * taper[shadow_mask])

    # Midtone (gamma)
    mid_mask = (xs >= 1.0/7.0) & (xs <= 6.0/7.0)
    xs_mid = xs[mid_mask]
    x_norm = (xs_mid - 1.0/7.0) / (5.0/7.0)
    y_old = out[:, mid_mask]
    y_lo = out[:, mid_mask][:, :1]
    y_hi = out[:, mid_mask][:, -1:]
    span = np.clip(y_hi - y_lo, 1e-6, None)
    y_norm = (y_old - y_lo) / span
    y_gamma = np.power(np.clip(y_norm, 0.0, 1.0), 1.0 / np.clip(gamma[:, None], 0.3, 2.0))
    y_new = y_lo + y_gamma * span
    w = np.sin(np.pi * x_norm) ** 2
    out[:, mid_mask] = y_old * (1 - w) + y_new * w

    # Highlight: x > 5/7
    hi_mask = xs > (5.0/7.0)
    taper_hi = np.clip((xs - 5.0/7.0) / (2.0/7.0), 0.0, 1.0)
    out[:, hi_mask] += (highlight_delta[:, None] * taper_hi[hi_mask])

    return np.clip(out, 0.0, 1.0)


def apply_curve_at_zones(curve_256, zone_vals):
    """
    curve_256 : (N, 256)   tonemap curve
    zone_vals : (N, 25)    source zone means (PQ)
    returns   : (N, 25)    tonemapped zone means
    """
    N, K = zone_vals.shape
    out = np.empty_like(zone_vals, dtype=np.float32)
    zv = np.clip(zone_vals, 0.0, 1.0)
    pos = zv * (N_PTS - 1)
    lo = np.clip(pos.astype(np.int32), 0, N_PTS - 2)
    hi = lo + 1
    frac = pos - lo
    for i in range(N):
        out[i] = curve_256[i, lo[i]] * (1 - frac[i]) + curve_256[i, hi[i]] * frac[i]
    return out


def depth_stats(name, pres):
    m = float(pres.mean()); md = float(np.median(pres))
    p10 = float(np.percentile(pres, 10)); p90 = float(np.percentile(pres, 90))
    p50_up = float((pres >= 0.90).mean()) * 100
    p50_dn = float((pres <  0.50).mean()) * 100
    return (m, md, p10, p90, p50_up, p50_dn)


def main():
    cache = Path.home() / "comparison_cache"
    log("Loading cache (features, targets, titles)...")
    tr = np.load(cache / "train.npz", allow_pickle=True)
    va = np.load(cache / "val.npz",   allow_pickle=True)
    X_tr = tr["X"]; X_va = va["X"]
    y_hi_tr = tr["y_hi"]; y_hi_va = va["y_hi"]
    y_sh_tr = tr["y_sh"]; y_sh_va = va["y_sh"]
    y_g_tr  = tr["y_g"];  y_g_va  = va["y_g"]
    titles = va["titles"].astype(str)
    log(f"  train X={X_tr.shape}  val X={X_va.shape}")

    N_TREES = 200
    log(f"Training 6 models (3 baseline + 3 decomposed) at {N_TREES} trees each...")

    # Baselines (production-equivalent)
    t0 = time.time()
    b_hi = mkreg(N_TREES).fit(X_tr, y_hi_tr, verbose=False)
    b_sh = mkreg(N_TREES).fit(X_tr, y_sh_tr, verbose=False)
    b_g  = mkreg(N_TREES).fit(X_tr, y_g_tr,  verbose=False)
    log(f"  baselines done ({time.time()-t0:.1f}s)")

    # Decomposed (improved)
    t0 = time.time()
    d_hi = train_decomp_3class(X_tr, y_hi_tr, tau=0.02, lo=-0.30, hi=0.50, n=N_TREES)
    d_sh = train_decomp_2class(X_tr, y_sh_tr, tau=0.02, hi=0.40, n=N_TREES)
    d_g  = train_decomp_3class(X_tr, y_g_tr - 1.0, tau=0.02, lo=-0.5, hi=0.5, n=N_TREES)
    log(f"  decomposed done ({time.time()-t0:.1f}s)")

    # Predictions on val
    log("Generating val predictions for both pipelines...")
    base_hi = b_hi.predict(X_va).astype(np.float32)
    base_sh = b_sh.predict(X_va).astype(np.float32)
    base_g  = b_g.predict(X_va).astype(np.float32)

    impr_hi = predict_decomp_3class(d_hi, X_va, center=0.0)
    impr_sh = predict_decomp_2class(d_sh, X_va)
    impr_g  = predict_decomp_3class(d_g,  X_va, center=1.0)

    # Load spline_y and zone means for val (not in cache)
    log("Loading val CSV for spline_y and zone_mean_5x5...")
    val_path = Path.home() / "mnt" / "unplugged-rk3588" / "TrainData" / "val_dataset.csv"
    df = pd.read_csv(val_path)
    log(f"  {len(df):,} rows")

    spline_cols = [f"spline_y_{i}" for i in range(N_PTS)]
    spline_y = df[spline_cols].values.astype(np.float32)
    zm_cols = [f"zone_mean_5x5_r{r}_c{c}" for r in range(5) for c in range(5)]
    zm = df[zm_cols].values.astype(np.float32)
    maxscl = df["maxscl"].values.astype(np.float32)

    # Align with cache valid rows (cache filters to finite rows; CSV rows may be more)
    # For simplicity: assume cache order matches first N valid rows of CSV.
    # Both valid filters pass 36078/36078 so they should match.
    if len(spline_y) != len(y_hi_va):
        log(f"  WARNING: CSV rows {len(spline_y)} != cache val rows {len(y_hi_va)}")
        n = min(len(spline_y), len(y_hi_va))
        spline_y = spline_y[:n]; zm = zm[:n]; maxscl = maxscl[:n]

    # Build gold trims for the 4th pipeline (for reference)
    raw_offset = df["trim_2081_offset"].fillna(2048.0).values.astype(np.float32)
    shadow_dev = df["shadow_dev"].fillna(0.0).values.astype(np.float32)
    lift_delta = np.maximum(0, raw_offset - 2048) / (2269 - 2048)
    shadow_crush = np.clip(np.maximum(0, -shadow_dev) / 0.10, 0, 1)
    gold_sh = np.clip((lift_delta*0.6 + shadow_crush*0.4)*0.4, 0, 0.40).astype(np.float32)

    power = df["trim_2081_power"].values.astype(np.float32)
    valid_g = (power >= 200) & (power <= 4095)
    gold_g = np.clip(2048.0 / np.where(valid_g, power, 1.0), 0.5, 1.5).astype(np.float32)
    gold_hi = y_hi_va  # same as the target

    # Build each pipeline's per-scene 256-pt curve
    log("Constructing per-scene curves for 3 ML pipelines...")
    base_curves = apply_adjustments_to_curve(spline_y, base_sh, base_g, base_hi)
    impr_curves = apply_adjustments_to_curve(spline_y, impr_sh, impr_g, impr_hi)
    gold_curves = apply_adjustments_to_curve(spline_y, gold_sh, gold_g, gold_hi)

    # Apply to zone means
    log("Applying each curve to 25 source zones...")
    out_spline = apply_curve_at_zones(spline_y,    zm)
    out_base   = apply_curve_at_zones(base_curves, zm)
    out_impr   = apply_curve_at_zones(impr_curves, zm)
    out_gold   = apply_curve_at_zones(gold_curves, zm)

    src_std    = zm.std(axis=1).astype(np.float32)
    spline_std = out_spline.std(axis=1)
    base_std   = out_base.std(axis=1)
    impr_std   = out_impr.std(axis=1)
    gold_std   = out_gold.std(axis=1)

    good = src_std > 1e-4
    pres_spline = spline_std[good] / src_std[good]
    pres_base   = base_std[good]   / src_std[good]
    pres_impr   = impr_std[good]   / src_std[good]
    pres_gold   = gold_std[good]   / src_std[good]
    maxscl_g    = maxscl[good]
    titles_g    = titles[good] if len(titles) >= good.sum() else titles

    # =========================================================
    # REPORT
    # =========================================================
    print("\n" + "=" * 100)
    print("DEPTH PRESERVATION — FULL FOUR-PIPELINE COMPARISON  (val set, trim_2081)")
    print("  metric: output_zone_std / source_zone_std  (1.0 = fully preserved; <1 = flattened)")
    print("=" * 100)
    print(f"\n  Valid scenes: {good.sum():,}\n")
    print(f"  {'Pipeline':<18s} {'mean':>7s} {'median':>7s} {'p10':>7s} {'p90':>7s} {'≥0.90%':>7s} {'<0.50%':>7s}")
    print("  " + "-" * 65)
    for name, pres in [
        ("Spline (fallback)",     pres_spline),
        ("Baseline ML (prod)",    pres_base),
        ("Improved ML (new)",     pres_impr),
        ("Gold DV (ceiling)",     pres_gold),
    ]:
        m, md, p10, p90, p90p, p50p = depth_stats(name, pres)
        print(f"  {name:<18s} {m:>7.3f} {md:>7.3f} {p10:>7.3f} {p90:>7.3f} {p90p:>6.1f}% {p50p:>6.1f}%")

    # ---- Brightness-correlation of depth loss (the key finding)
    print("\n  Correlation of DEPTH LOSS with scene brightness (maxscl)")
    print("    (negative = preserves more on bright | positive = loses more on bright)")
    for name, pres in [
        ("Spline",      pres_spline),
        ("Baseline ML", pres_base),
        ("Improved ML", pres_impr),
        ("Gold DV",     pres_gold),
    ]:
        c = float(np.corrcoef(1 - pres, maxscl_g)[0, 1])
        print(f"    {name:<14s} corr = {c:+.3f}")

    # ---- Per-decile brightness breakdown
    print("\n  Depth preservation by source brightness decile (lower=darker, upper=brighter):")
    order = np.argsort(maxscl_g)
    deciles = np.array_split(order, 10)
    print(f"    {'dec':>3s} {'maxscl':>8s} {'spline':>8s} {'base-ML':>8s} {'impr-ML':>8s} {'gold':>8s}")
    for i, d in enumerate(deciles, 1):
        mx = float(maxscl_g[d].mean())
        print(f"    {i:>3d} {mx:>8.3f} {pres_spline[d].mean():>8.3f} "
              f"{pres_base[d].mean():>8.3f} {pres_impr[d].mean():>8.3f} {pres_gold[d].mean():>8.3f}")

    # ---- Head-to-head: improved vs baseline, scene-by-scene
    print("\n  HEAD-TO-HEAD: Improved ML vs Baseline ML (depth preservation)")
    diff = pres_impr - pres_base
    win = float((diff > 0.01).mean()) * 100
    tie = float((np.abs(diff) <= 0.01).mean()) * 100
    loss = 100 - win - tie
    print(f"    improved preserves MORE depth : {win:.1f}% of scenes")
    print(f"    tied  (|Δ| ≤ 0.01)            : {tie:.1f}%")
    print(f"    improved preserves LESS        : {loss:.1f}%")
    print(f"    mean preservation lift (impr − base): {diff.mean():+.4f}")

    # Where does the improvement help most? By brightness.
    print("\n  Improved-vs-Baseline lift by brightness decile:")
    print(f"    {'dec':>3s} {'maxscl':>8s} {'base':>8s} {'impr':>8s} {'lift':>9s}")
    for i, d in enumerate(deciles, 1):
        b_m = pres_base[d].mean()
        i_m = pres_impr[d].mean()
        print(f"    {i:>3d} {maxscl_g[d].mean():>8.3f} {b_m:>8.3f} {i_m:>8.3f} {i_m - b_m:>+9.4f}")

    # Per-title table (top wins and bottom losses for improved vs baseline)
    print("\n  Per-title depth-preservation (improved − baseline):")
    rows = []
    for t in sorted(set(titles_g)):
        m = titles_g == t
        if m.sum() < 50: continue
        b = pres_base[m].mean(); i_ = pres_impr[m].mean(); g = pres_gold[m].mean(); s = pres_spline[m].mean()
        rows.append((t, m.sum(), s, b, i_, g, i_ - b))
    rows.sort(key=lambda r: -r[6])
    print(f"    {'title':<30s} {'N':>6s} {'spline':>7s} {'base':>7s} {'impr':>7s} {'gold':>7s} {'Δ i-b':>8s}")
    print("    (top 8 improved-vs-baseline wins)")
    for r in rows[:8]:
        print(f"    {r[0]:<30s} {r[1]:>6,d} {r[2]:>7.3f} {r[3]:>7.3f} {r[4]:>7.3f} {r[5]:>7.3f} {r[6]:>+8.4f}")
    print("    (bottom 4 — improved preserves LESS than baseline)")
    for r in rows[-4:]:
        print(f"    {r[0]:<30s} {r[1]:>6,d} {r[2]:>7.3f} {r[3]:>7.3f} {r[4]:>7.3f} {r[5]:>7.3f} {r[6]:>+8.4f}")

    # Verdict — placement relative to Spline / Gold ceiling and floor
    print("\n" + "=" * 100)
    print("VERDICT")
    print("=" * 100)
    S = pres_spline.mean(); B = pres_base.mean(); I = pres_impr.mean(); G = pres_gold.mean()
    print(f"  Spline       : {S:.3f}  ← physically maximum depth preservation (ungraded shape)")
    print(f"  Baseline ML  : {B:.3f}")
    print(f"  Improved ML  : {I:.3f}  ← our new pipeline")
    print(f"  Gold DV      : {G:.3f}  ← colourist-authored compression (artistic ceiling)")
    print()
    print(f"  Improved vs baseline: {(I-B):+.4f} in preservation ratio ({(I-B)/B*100:+.2f}% relative)")
    print(f"  Improved vs gold:    {(I-G):+.4f}  (closer to 0 = tracks colourist intent better)")
    print(f"  Improved vs spline:  {(I-S):+.4f}  (expected negative: tracks gold, not raw contrast)")


if __name__ == "__main__":
    main()
