"""
perceptual_headroom.py — Moonshot #2, experiment 1:
  Does DV gold win under a PERCEPTUAL local-contrast metric, or is there headroom?

Method (zone-level proxy; pixel-level needs rendered frames, see notes):
  * Reference viewing: source on a 1000-nit mastering display, 0.005-nit black, dark room.
  * Target viewing   : output on a DISPLAY_PEAK-nit panel, 0.1-nit black, plus ambient
                       reflection (swept 0 / 0.5 / 2 nits).
  * For every 5x5 zone, local contrast = |PQ(L_max_seen) − PQ(L_mean_seen)| × 4095.
    PQ was built so a 12-bit code step is at or just below a visibility threshold
    (Barten), so these units are ~"just-noticeable differences" (PQ-JND).
  * Only zones whose SOURCE contrast is ≥ 2 PQ-JND count (otherwise nothing visible to keep).
  * Preservation P = Σ min(out, src) / Σ src   (exaggeration reported separately, not rewarded)

Pipelines (all clipped by the same physical display):
  spline         libplacebo spline (display-referred, ~143-nit ceiling)
  base_ml        production-style single regressors, applied to spline (approximation)
  impr_ml        decomposed 86-feature heads, applied to spline (approximation)
  gold_clip      DV RPU reshape output, hard-clipped at panel peak
  gold_shoulder  DV RPU reshape output + generic soft shoulder (stand-in for DV display mgmt)
  identity_clip  source shown as-is, clipped at panel peak (a "do nothing" reference)
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from mc_target_diagnostic_v2 import eval_gold_at_scene_values
from depth_preservation_full import apply_adjustments_to_curve

DISPLAY_PEAK = 143.0     # nits — matches the spline ceiling (PQ 0.5444)
DISPLAY_BLACK = 0.10     # nits
REF_PEAK, REF_BLACK = 1000.0, 0.005
AMBIENTS = [0.0, 0.5, 2.0]   # reflected room light on the panel, nits
MIN_SRC_JND = 2.0
CACHE = Path.home() / "comparison_cache"
DATA = Path.home() / "mnt" / "unplugged-rk3588" / "TrainData" / "val_dataset.csv"

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

M1, M2, C1, C2, C3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
def pq2nits(p):
    p = np.clip(p, 0, 1); e = p ** (1 / M2)
    return 10000 * (np.maximum(e - C1, 0) / (C2 - C3 * e)) ** (1 / M1)
def nits2pq(n):
    y = np.clip(n / 10000.0, 0, 1) ** M1
    return ((C1 + C2 * y) / (1 + C3 * y)) ** M2

def interp_curve(curve, vals):
    pos = np.clip(vals, 0, 1) * 255.0
    lo = np.clip(pos.astype(np.int32), 0, 254); fr = pos - lo
    rows = np.arange(len(curve))[:, None]
    return curve[rows, lo] * (1 - fr) + curve[rows, lo + 1] * fr

def soft_shoulder_pq(e, peak_nits):
    """Monotone soft clip in PQ: identity below knee, tanh roll-off to panel peak."""
    tp = nits2pq(peak_nits); k = 0.8 * tp
    out = np.where(e <= k, e, k + (tp - k) * np.tanh((e - k) / max(tp - k, 1e-6)))
    return out

def seen(nits_out, ambient):
    return np.minimum(nits_out, DISPLAY_PEAK) + DISPLAY_BLACK + ambient

def jnd(a_nits, b_nits):
    return np.abs(nits2pq(a_nits) - nits2pq(b_nits)) * 4095.0

def main():
    log("loading val CSV...")
    df = pd.read_csv(DATA)
    zm = df[[f"zone_mean_5x5_r{r}_c{c}" for r in range(5) for c in range(5)]].values.astype(np.float32)
    zx = df[[f"zone_max_5x5_r{r}_c{c}" for r in range(5) for c in range(5)]].values.astype(np.float32)
    spline = df[[f"spline_y_{i}" for i in range(256)]].values.astype(np.float32)
    titles = df["title_key"].values

    # Gold (raw RPU reshape) at the 50 zone values
    g_all, valid = eval_gold_at_scene_values(df, np.hstack([zm, zx]))
    if not valid.all():
        log(f"  WARNING {int((~valid).sum())} invalid gold rows dropped")
    keep = valid
    zm, zx, spline, titles, g_all = zm[keep], zx[keep], spline[keep], titles[keep], g_all[keep]

    # ML curves (approximation: head outputs applied as regional edits to the spline)
    va = np.load(CACHE / "val.npz", allow_pickle=True)
    gold_sh = va["y_sh"][keep]  # unused here, kept for reference
    preds = {k: np.load(CACHE / f"val_pred_{k}.npy")[keep] for k in
             ["base_hi", "base_sh", "base_g", "impr_hi", "impr_sh", "impr_g"]}
    base_curve = apply_adjustments_to_curve(spline, preds["base_sh"], preds["base_g"], preds["base_hi"])
    impr_curve = apply_adjustments_to_curve(spline, preds["impr_sh"], preds["impr_g"], preds["impr_hi"])

    # Output PQ at zone mean / zone max for each pipeline
    out_pq = {
        "spline":        (interp_curve(spline, zm),     interp_curve(spline, zx)),
        "base_ml":       (interp_curve(base_curve, zm), interp_curve(base_curve, zx)),
        "impr_ml":       (interp_curve(impr_curve, zm), interp_curve(impr_curve, zx)),
        "gold_clip":     (g_all[:, :25], g_all[:, 25:]),
        "gold_shoulder": (soft_shoulder_pq(g_all[:, :25], DISPLAY_PEAK), soft_shoulder_pq(g_all[:, 25:], DISPLAY_PEAK)),
        "identity_clip": (zm, zx),
    }

    # Source contrast on the reference display
    src_m = np.minimum(pq2nits(zm), REF_PEAK) + REF_BLACK
    src_x = np.minimum(pq2nits(zx), REF_PEAK) + REF_BLACK
    src_j = jnd(src_x, src_m)
    mask = src_j >= MIN_SRC_JND
    band = np.where(zm < 0.25, 0, np.where(zm < 0.50, 1, 2))   # shadow / mid / highlight by zone mean
    band_names = ["shadow (<0.25 PQ)", "mid (0.25-0.50)", "highlight (>0.50)"]

    clip_frac = {k: float((pq2nits(v[1]) > DISPLAY_PEAK).mean()) for k, v in out_pq.items()}

    results = {}
    for amb in AMBIENTS:
        for name, (om, ox) in out_pq.items():
            o_j = jnd(seen(pq2nits(ox), amb), seen(pq2nits(om), amb))
            kept = np.minimum(o_j, src_j) * mask
            exag = np.maximum(o_j - src_j, 0) * mask
            results[(amb, name)] = (kept, exag, o_j)

    names = list(out_pq.keys())
    print("\n" + "=" * 96)
    print(f"PERCEPTUAL LOCAL-CONTRAST PRESERVATION  (panel {DISPLAY_PEAK:.0f} nits, black {DISPLAY_BLACK} nits)")
    print("  P = share of visible SOURCE zone contrast (PQ-JND) still visible on the panel; 1.0 = all kept")
    print("=" * 96)
    print(f"  zones with visible source contrast (≥{MIN_SRC_JND} JND): {mask.mean()*100:.1f}%   "
          f"median source contrast {np.median(src_j[mask]):.0f} JND")
    print(f"  fraction of zone-max values above panel peak (will clip): " +
          "  ".join(f"{k}={v*100:.1f}%" for k, v in clip_frac.items()))

    S = (src_j * mask).sum()
    for amb in AMBIENTS:
        print(f"\n  ambient reflection {amb} nits")
        print(f"    {'pipeline':<15s} {'P overall':>9s}  " + "  ".join(f"{b:>18s}" for b in band_names) + f"  {'exaggeration':>12s}")
        for name in names:
            kept, exag, _ = results[(amb, name)]
            per_band = []
            for b in range(3):
                mb = mask & (band == b)
                per_band.append(kept[mb].sum() / max((src_j * mb).sum(), 1e-9))
            print(f"    {name:<15s} {kept.sum()/S:>9.3f}  " + "  ".join(f"{v:>18.3f}" for v in per_band)
                  + f"  {exag.sum()/S:>12.3f}")

    # Head-to-head per scene at the realistic ambient (0.5 nits)
    amb = 0.5
    per_scene = {n: results[(amb, n)][0].sum(1) / np.maximum((src_j * mask).sum(1), 1e-9) for n in names}
    has = (src_j * mask).sum(1) > 0
    print(f"\n  per-scene wins at ambient {amb} nits (scenes with visible source contrast: {has.sum():,})")
    for a, b in [("gold_shoulder", "spline"), ("gold_shoulder", "impr_ml"), ("impr_ml", "base_ml"),
                 ("impr_ml", "spline"), ("gold_clip", "gold_shoulder")]:
        d = per_scene[a][has] - per_scene[b][has]
        print(f"    {a:>13s} vs {b:<13s}: {a} better in {(d > 0.01).mean()*100:5.1f}%  "
              f"tied {(abs(d) <= 0.01).mean()*100:5.1f}%  worse {(d < -0.01).mean()*100:5.1f}%  mean Δ {d.mean():+.3f}")

    # Best available pipeline per scene vs gold — the "headroom" number
    stack = np.stack([per_scene[n] for n in ["spline", "base_ml", "impr_ml", "gold_shoulder"]], 1)[has]
    best = stack.max(1); gold = per_scene["gold_shoulder"][has]
    print(f"\n  HEADROOM vs gold_shoulder (ambient {amb}): best-of-4 per scene minus gold")
    print(f"    mean {np.mean(best - gold):+.3f}   p50 {np.median(best - gold):+.3f}   "
          f"p90 {np.percentile(best - gold, 90):+.3f}   scenes where gold is NOT best: {((best - gold) > 0.01).mean()*100:.1f}%")

    # Per title: gold vs best non-gold
    print(f"\n  per title (ambient {amb}): P for gold_shoulder / impr_ml / spline")
    rows = []
    for t in sorted(set(titles[has])):
        m = titles[has] == t
        rows.append((t, m.sum(), per_scene["gold_shoulder"][has][m].mean(),
                     per_scene["impr_ml"][has][m].mean(), per_scene["spline"][has][m].mean()))
    rows.sort(key=lambda r: r[2])
    for t, n, g, i, s in rows:
        flag = "  ← headroom" if max(i, s) - g > 0.03 else ""
        print(f"    {t:<28s} {n:>6,d}  gold {g:.3f}  impr {i:.3f}  spline {s:.3f}{flag}")

if __name__ == "__main__":
    main()
