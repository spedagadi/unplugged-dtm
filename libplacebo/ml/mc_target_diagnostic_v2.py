"""
mc_target_diagnostic_v2.py — MC target: source vs rk3588-pipeline LC loss
=========================================================================
Correct target definition for the rk3588 Hable+ML pipeline.

Approach: use gold curve as PROXY for rk3588 output (since ML heads are
trained to match gold, if they perform well the post-ML rk3588 tonemap
approximates gold's shape). Measure:

  src_lc[z]    = zone_max[z] − zone_mean[z]                       (source LC)
  pipeline_lc[z] = gold(zone_max[z]) − gold(zone_mean[z])         (post-pipeline LC)

Scene-level:
  src_lc      = mean over 25 zones of src_lc
  pipeline_lc = mean over 25 zones of pipeline_lc
  gap         = max(0, src_lc − pipeline_lc)       (LC lost by pipeline)
  mc_target   = clip(2 × gap / max(src_lc, eps), 0, 0.5)

Interpretation:
  HIGH target → pipeline (colourist) crushed a lot of source LC,
                MC should recover it
  LOW target  → source already had little LC, or pipeline preserved it well

Dark dramas with crushed shadows → src_lc high, pipeline_lc low → HIGH target
Nature docs with gentle grading   → both low or both moderate → LOW target
Bright flat animation             → both low → LOW target
"""
import time
from pathlib import Path
import numpy as np, pandas as pd

COEF_SCALE = 1.0 / (2 ** 23)
MAX_SEGS = 8
INPUT_MAX = 1023.0
DATA_DIR = Path.home() / "mnt" / "unplugged-rk3588" / "TrainData"


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def eval_gold_at_scene_values(df, per_scene_xs):
    """Vectorized per-row evaluation of gold polynomial at that row's K input values."""
    N, K = per_scene_xs.shape
    out = np.full((N, K), np.nan, dtype=np.float32)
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
        try: raw = [float(p) for p in pivots_raw[i].split()]
        except Exception: continue
        if len(raw) < 2: continue
        pivots = np.cumsum(raw) / INPUT_MAX
        n_use = min(n_segs, len(pivots) - 1, MAX_SEGS)
        if n_use < 1: continue

        xs_i = per_scene_xs[i]
        seg_idx = np.searchsorted(pivots[:n_use], xs_i, side='right') - 1
        seg_idx = np.clip(seg_idx, 0, n_use - 1)
        c0s = c0[i, seg_idx]; c1s = c1[i, seg_idx]; c2s = c2[i, seg_idx]
        ords = orders[i, seg_idx]
        ys = c0s + c1s * xs_i
        quad_mask = ords != 1
        ys[quad_mask] += c2s[quad_mask] * xs_i[quad_mask] ** 2

        if np.all(np.isfinite(ys)):
            out[i] = ys.astype(np.float32)
            valid[i] = True
    return out, valid


def process_split(split_name):
    path = DATA_DIR / f"{split_name}_dataset.csv"
    log(f"Loading {split_name} CSV...")
    t0 = time.time()
    df = pd.read_csv(path)
    log(f"  {len(df):,} rows in {time.time()-t0:.1f}s")

    zm_cols = [f"zone_mean_5x5_r{r}_c{c}" for r in range(5) for c in range(5)]
    zx_cols = [f"zone_max_5x5_r{r}_c{c}"  for r in range(5) for c in range(5)]
    zm = df[zm_cols].values.astype(np.float32)   # (N, 25)
    zx = df[zx_cols].values.astype(np.float32)   # (N, 25)

    log("  Evaluating gold curve at zone values (as rk3588 pipeline proxy)...")
    t0 = time.time()
    xs_all = np.hstack([zm, zx]).astype(np.float32)
    gold_at_all, valid = eval_gold_at_scene_values(df, xs_all)
    log(f"    done {time.time()-t0:.1f}s valid={valid.sum():,}/{len(df):,}")
    pipeline_at_zm = gold_at_all[:, :25]
    pipeline_at_zx = gold_at_all[:, 25:]

    df_v = df.loc[valid].reset_index(drop=True)
    zm = zm[valid]; zx = zx[valid]
    pipeline_at_zm = pipeline_at_zm[valid]
    pipeline_at_zx = pipeline_at_zx[valid]

    # Per-zone LC (always >= 0 since zx >= zm)
    src_lc_z      = (zx - zm).clip(min=0)                           # (N, 25)
    pipeline_lc_z = (pipeline_at_zx - pipeline_at_zm).clip(min=0)

    src_lc      = src_lc_z.mean(axis=1)
    pipeline_lc = pipeline_lc_z.mean(axis=1)

    gap       = np.maximum(0.0, src_lc - pipeline_lc)
    mc_target = np.clip(2.0 * gap / np.maximum(src_lc, 1e-4), 0.0, 0.5).astype(np.float32)
    mc_target = np.nan_to_num(mc_target, nan=0.0, posinf=0.5, neginf=0.0)

    return df_v, mc_target, src_lc, pipeline_lc


def report(split_name, mc_target, df_v, src_lc, pipeline_lc):
    print(f"\n  === {split_name.upper()} — MC target (source-vs-pipeline LC gap) ===")
    print(f"    N={len(mc_target):,}  mean={mc_target.mean():.4f}  std={mc_target.std():.4f}  "
          f"range=[{mc_target.min():.4f}, {mc_target.max():.4f}]")
    qs = np.percentile(mc_target, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    print(f"    p1={qs[0]:.4f}  p5={qs[1]:.4f}  p10={qs[2]:.4f}  p25={qs[3]:.4f}  p50={qs[4]:.4f}")
    print(f"    p75={qs[5]:.4f}  p90={qs[6]:.4f}  p95={qs[7]:.4f}  p99={qs[8]:.4f}")

    print(f"    class fractions:")
    for thresh in (0.05, 0.10, 0.15, 0.20):
        low  = (mc_target < thresh).mean() * 100
        mid  = ((mc_target >= thresh) & (mc_target < 2*thresh)).mean() * 100
        high = (mc_target >= 2*thresh).mean() * 100
        print(f"      @ (low <{thresh:.2f} | mid {thresh:.2f}-{2*thresh:.2f} | high >{2*thresh:.2f}):"
              f"  low={low:4.1f}%  mid={mid:4.1f}%  high={high:4.1f}%")

    from scipy.stats import skew, kurtosis
    sk = float(skew(mc_target))
    ku = float(kurtosis(mc_target))
    bc = (sk**2 + 1) / max(ku + 3, 0.1)
    zero_frac = float((mc_target < 0.005).mean()) * 100
    tail_frac = float((mc_target > 0.30).mean()) * 100
    print(f"    skewness={sk:+.3f}  kurtosis={ku:+.3f}  bimodality_coef={bc:.3f}")
    print(f"    scenes with target ≈ 0 (< 0.005): {zero_frac:.1f}%")
    print(f"    scenes with high target (> 0.30): {tail_frac:.1f}%")

    # Also report the raw LC values for sanity
    print(f"    source_lc:   mean={src_lc.mean():.4f}")
    print(f"    pipeline_lc: mean={pipeline_lc.mean():.4f}")
    print(f"    mean compression ratio: pipeline_lc / source_lc = "
          f"{(pipeline_lc.mean() / max(src_lc.mean(), 1e-6)):.3f}")


def main():
    # Train split — save target for next step but don't verbose-report
    df_tr, tgt_tr, src_tr, pipe_tr = process_split("train")
    report("train", tgt_tr, df_tr, src_tr, pipe_tr)
    np.save(Path.home() / "comparison_cache" / "train_mc_target_v2.npy", tgt_tr)

    # Val split
    df_va, tgt_va, src_va, pipe_va = process_split("val")
    report("val", tgt_va, df_va, src_va, pipe_va)
    np.save(Path.home() / "comparison_cache" / "val_mc_target_v2.npy", tgt_va)

    # Per-title breakdown on val — this is what should flip from v1
    titles = df_va["title_key"].values
    print(f"\n  === Per-title mean MC target (where MC should land, sorted desc) ===")
    rows = []
    for t in sorted(set(titles)):
        m = titles == t
        if m.sum() < 50: continue
        rows.append((t, m.sum(), float(tgt_va[m].mean()), float(tgt_va[m].std()),
                     float(src_va[m].mean()), float(pipe_va[m].mean())))
    rows.sort(key=lambda r: -r[2])
    print(f"    {'title':<30s} {'N':>6s}  {'target_mean':>11s}  {'target_std':>10s}  {'src_lc':>7s}  {'pipe_lc':>7s}")
    for name, n, mu, sd, sl, pl in rows:
        print(f"    {name:<30s} {n:>6,d}  {mu:>11.4f}  {sd:>10.4f}  {sl:>7.4f}  {pl:>7.4f}")


if __name__ == "__main__":
    main()
