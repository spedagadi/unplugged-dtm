"""
validate_specular_signal.py — Can we detect specular highlights and supervise on them?
=========================================================================================
Three-step validation:
  (1) Compute 3 candidate specular-detector scores per scene from features already in the CSV.
  (2) Report distributions — look for a clear tail that identifies specular-rich scenes
      vs the diffuse-bright population, and check that the three agree.
  (3) Use the gold DV curve's highlight-region overshoot as a supervisory target.
      Compute it per scene, then check whether flagged-specular scenes systematically
      show more overshoot than non-flagged. If yes, the signal is real and we have a
      supervised target waiting.

Outputs decisions, not model artefacts.
"""
import time
from pathlib import Path
import numpy as np, pandas as pd

COEF_SCALE = 1.0/(2**23)
MAX_SEGS = 8
INPUT_MAX = 1023.0
DATA_DIR = Path.home() / "mnt" / "unplugged-rk3588" / "TrainData"

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def eval_gold_at(df, xs):
    """Evaluate gold DV polynomial at xs (1D). Returns (N, len(xs)) + valid mask."""
    N = len(df)
    out = np.full((N, len(xs)), np.nan, dtype=np.float32)
    valid = np.zeros(N, dtype=bool)
    n_segs_arr = df["poly_num_segs"].fillna(0).astype(int).values
    pivots_raw = df["poly_pivots"].astype(str).values
    orders = df[[f"seg{s}_order" for s in range(MAX_SEGS)]].fillna(2).values.astype(np.int32)
    c0s = df[[f"seg{s}_c0" for s in range(MAX_SEGS)]].fillna(0).values.astype(np.float64) * COEF_SCALE
    c1s = df[[f"seg{s}_c1" for s in range(MAX_SEGS)]].fillna(0).values.astype(np.float64) * COEF_SCALE
    c2s = df[[f"seg{s}_c2" for s in range(MAX_SEGS)]].fillna(0).values.astype(np.float64) * COEF_SCALE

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
                y = c0s[i, s] + c1s[i, s] * x
            else:
                y = c0s[i, s] + c1s[i, s] * x + c2s[i, s] * x * x
            if not np.isfinite(y): ok = False; break
            ys[j] = y
        if ok:
            out[i] = ys; valid[i] = True
    return out, valid


def main():
    log("Loading val CSV...")
    df = pd.read_csv(DATA_DIR / "val_dataset.csv")
    log(f"  {len(df):,} rows")

    maxscl = df["maxscl"].values.astype(np.float32)
    avgrgb = df["average_maxrgb"].values.astype(np.float32)
    frac_br = df["fraction_bright_pixels"].values.astype(np.float32)

    # --- A) peak-to-average ratio
    specA = maxscl / np.clip(avgrgb, 1e-4, None)

    # --- B) zone-level local contrast: max over zones of (zone_max - zone_mean)
    zmax = df[[f"zone_max_5x5_r{r}_c{c}"  for r in range(5) for c in range(5)]].values.astype(np.float32)
    zmean= df[[f"zone_mean_5x5_r{r}_c{c}" for r in range(5) for c in range(5)]].values.astype(np.float32)
    local_contrast = zmax - zmean                     # (N, 25)
    specB = local_contrast.max(axis=1)                # scene-level: biggest per-zone cliff

    # --- C) sparse-bright product: high peak × low bright fraction
    specC = maxscl * (1.0 - np.clip(frac_br, 0.0, 1.0))

    # Combined composite (sum of per-metric rank-normalisations)
    def rank01(a):
        order = np.argsort(a)
        r = np.empty_like(order, dtype=np.float32)
        r[order] = np.linspace(0, 1, len(a), dtype=np.float32)
        return r
    rA = rank01(specA); rB = rank01(specB); rC = rank01(specC)
    spec_composite = (rA + rB + rC) / 3.0

    print("\n" + "=" * 90)
    print("STEP 1 — Specular candidate scores (val set, 36,078 scenes)")
    print("=" * 90)
    for name, s in [("A: maxscl/average_maxrgb", specA),
                    ("B: max(zone_max − zone_mean)", specB),
                    ("C: maxscl × (1 − bright_frac)", specC),
                    ("composite rank (A+B+C)/3",    spec_composite)]:
        print(f"\n  {name}:")
        print(f"    mean={s.mean():.4f}  std={s.std():.4f}  "
              f"range=[{s.min():.4f}, {s.max():.4f}]")
        qs = np.percentile(s, [10, 25, 50, 75, 90, 95, 99])
        print(f"    p10={qs[0]:.4f}  p25={qs[1]:.4f}  p50={qs[2]:.4f}  "
              f"p75={qs[3]:.4f}  p90={qs[4]:.4f}  p95={qs[5]:.4f}  p99={qs[6]:.4f}")

    # Agreement between the three
    print("\n  Pairwise correlations between detectors:")
    for (n1, s1), (n2, s2) in [
        (("A", specA), ("B", specB)),
        (("A", specA), ("C", specC)),
        (("B", specB), ("C", specC)),
    ]:
        c = float(np.corrcoef(s1, s2)[0,1])
        print(f"    {n1} vs {n2}:  corr = {c:+.3f}")

    # --- STEP 2 — flag top 10% / 25% as specular candidates
    thr_top10 = np.percentile(spec_composite, 90)
    thr_top25 = np.percentile(spec_composite, 75)
    flag10 = spec_composite >= thr_top10
    flag25 = spec_composite >= thr_top25
    log(f"\nFlagged top 10%: {flag10.sum():,} scenes  (composite ≥ {thr_top10:.3f})")
    log(f"Flagged top 25%: {flag25.sum():,} scenes  (composite ≥ {thr_top25:.3f})")

    # Which titles dominate the flagged set?
    titles = df["title_key"].values
    print("\n  Title distribution of top-10% flagged-specular scenes:")
    vc = pd.Series(titles[flag10]).value_counts().head(10)
    total_flag = flag10.sum()
    for t, c in vc.items():
        tc = (titles == t).sum()
        print(f"    {t:<30s} {c:>5,d} of {tc:>5,d} ({c/tc*100:4.1f}% of this title flagged)")

    # --- STEP 3 — supervision target: gold-curve overshoot at far-highlights
    log("\nReconstructing gold curve at 4 highlight x values (0.80, 0.90, 0.95, 1.00)...")
    xs_hi = np.array([0.80, 0.90, 0.95, 1.00], dtype=np.float32)
    t0 = time.time()
    gold_hi, valid = eval_gold_at(df, xs_hi)
    log(f"  done in {time.time()-t0:.1f}s  valid={valid.sum():,}")

    # Also get the spline baseline at those same xs
    spline_y = df[[f"spline_y_{i}" for i in range(256)]].values.astype(np.float32)
    pos = xs_hi * 255.0
    lo = pos.astype(np.int32); hi = np.clip(lo+1, 0, 255); frac = pos - lo
    spline_at_hi = spline_y[:, lo] * (1 - frac) + spline_y[:, hi] * frac   # (N, 4)

    # Overshoot per scene at each x
    overshoot = gold_hi - spline_at_hi    # positive = gold preserves specular above spline

    # Scene-level specular-preserve score: average overshoot across the 2 most-highlight xs
    scene_overshoot = overshoot[:, 2:4].mean(axis=1)   # mean of x=0.95 and x=1.00

    valid_all = valid
    print("\n" + "=" * 90)
    print("STEP 3 — Does flagged-specular correlate with gold-curve far-highlight overshoot?")
    print("=" * 90)
    print(f"\n  Gold highlight-region overshoot distribution (valid scenes only, n={valid_all.sum():,}):")
    o = scene_overshoot[valid_all]
    qs = np.percentile(o, [5, 25, 50, 75, 95])
    print(f"    mean={o.mean():+.4f}  std={o.std():.4f}")
    print(f"    p5={qs[0]:+.4f}  p25={qs[1]:+.4f}  p50={qs[2]:+.4f}  p75={qs[3]:+.4f}  p95={qs[4]:+.4f}")
    print(f"    fraction with POSITIVE overshoot (> +0.05): {(o > 0.05).mean()*100:5.1f}%")
    print(f"    fraction with NEGATIVE overshoot (< -0.05): {(o < -0.05).mean()*100:5.1f}%")

    # Compare flagged vs non-flagged
    for flag_name, flag in [("top-10% flagged", flag10), ("top-25% flagged", flag25)]:
        fv = flag & valid_all
        nv = (~flag) & valid_all
        print(f"\n  Gold overshoot by {flag_name}:")
        print(f"    {'flagged':<16s} n={fv.sum():>6,d}  mean overshoot = {scene_overshoot[fv].mean():+.4f}  "
              f"median = {np.median(scene_overshoot[fv]):+.4f}  "
              f"fraction positive>0.05 = {(scene_overshoot[fv] > 0.05).mean()*100:4.1f}%")
        print(f"    {'not flagged':<16s} n={nv.sum():>6,d}  mean overshoot = {scene_overshoot[nv].mean():+.4f}  "
              f"median = {np.median(scene_overshoot[nv]):+.4f}  "
              f"fraction positive>0.05 = {(scene_overshoot[nv] > 0.05).mean()*100:4.1f}%")
        lift = scene_overshoot[fv].mean() - scene_overshoot[nv].mean()
        print(f"    LIFT (flagged − not flagged) = {lift:+.4f}   "
              + ("[strong signal]" if abs(lift) > 0.02 else "[weak signal]"))

    # Correlation of each individual detector with overshoot
    print("\n  Pearson correlation of each specular score with gold far-highlight overshoot:")
    for name, s in [("A: maxscl/average_maxrgb", specA),
                    ("B: max(zone_max − zone_mean)", specB),
                    ("C: maxscl × (1 − bright_frac)", specC),
                    ("composite rank",              spec_composite)]:
        c = float(np.corrcoef(s[valid_all], scene_overshoot[valid_all])[0, 1])
        print(f"    {name:<35s} corr = {c:+.3f}")

    # Final verdict
    print("\n" + "=" * 90)
    print("VERDICT")
    print("=" * 90)
    best_corr = max(
        float(np.corrcoef(spec_composite[valid_all], scene_overshoot[valid_all])[0, 1]),
        float(np.corrcoef(specA[valid_all],          scene_overshoot[valid_all])[0, 1]),
        float(np.corrcoef(specB[valid_all],          scene_overshoot[valid_all])[0, 1]),
        float(np.corrcoef(specC[valid_all],          scene_overshoot[valid_all])[0, 1]),
    )
    flagged_lift_10 = scene_overshoot[flag10 & valid_all].mean() - scene_overshoot[(~flag10) & valid_all].mean()
    print(f"  Best detector correlation with gold overshoot: {best_corr:+.3f}")
    print(f"  Top-10% flagged scenes show {flagged_lift_10:+.4f} more overshoot than non-flagged")
    if best_corr > 0.3 and flagged_lift_10 > 0.02:
        print("  → SIGNAL IS REAL: specular detection + gold-curve supervision both viable.")
    elif best_corr > 0.15:
        print("  → PARTIAL SIGNAL: detection works but overshoot signal is moderate — needs")
        print("    either a better detector or a different supervisory target.")
    else:
        print("  → WEAK SIGNAL: the highlight-delta target already in use may capture all")
        print("    we can extract. Specular-preservation head would duplicate the highlight head.")


if __name__ == "__main__":
    main()
