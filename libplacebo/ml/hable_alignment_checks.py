"""
hable_alignment_checks.py — three offline checks on whether the ML heads are
trained in the coordinate system of the curve that ships (Hable on RK3588).

  drop_spline <highlight|shadow|gamma>
      Retrain the decomposed head on 78 features (86-feature contract minus
      spline_km_0..7). Compare with the 86-feature numbers from
      retrain_all_heads_no_bars.py (same trainer, same seeds).

  mismatch
      Shipped Hable vs libplacebo spline at the knot inputs, against the size
      of the improved-ML corrections at the same knots (val set).

  hitarget
      (a) Facts about the current highlight target (knots 6/7 vs scene content).
      (b) A content-anchored, level-free highlight target: share of each
          curve's output spent on the scene's top 0.1 PQ of input, gold minus
          Hable. Class balance, relation to the old target, learnability.

Shipped curve (native/render/fused_shader.h zionTone, fused_pass.cpp:349-355):
    m = clamp(hable(nits/sdrNits * exposure) / hable(ceilNits/sdrNits), 0, 1)
    ceilNits = title MaxCLL when sent, else 4.8 * sdrNits.
Modelled here with sdrNits = 143 (spline ceiling, PQ 0.5444), exposure 1.
"""

import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

import retrain_all_heads_no_bars as R
from depth_preservation_full import apply_adjustments_to_curve

CACHE = Path.home() / "comparison_cache"
SDR_NITS = 143.0
PANEL_PQ = 0.5444
KNOT_X = np.array([round(k * 255 / 7) / 255.0 for k in range(8)], dtype=np.float32)
SPLINE_IDX = list(range(77, 85))  # spline_km_* in both 88- and 86-feature layouts


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ---------------------------------------------------------------- PQ + Hable
M1, M2, C1, C2, C3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875


def pq2nits(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 0, 1)
    e = p ** (1 / M2)
    return 10000.0 * (np.maximum(e - C1, 0) / (C2 - C3 * e)) ** (1 / M1)


def nits2pq(n):
    y = np.clip(np.asarray(n, dtype=np.float64) / 10000.0, 0, 1)
    ym = y**M1
    return ((C1 + C2 * ym) / (1 + C3 * ym)) ** M2


def hable(x):
    A, B, C, D, E, F = 0.15, 0.50, 0.10, 0.20, 0.02, 0.30
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F


def hable_out_pq(x_pq, ceil_nits):
    """Shipped Hable, input PQ -> output PQ on a SDR_NITS panel."""
    nits = pq2nits(x_pq)
    m = np.clip(hable(nits / SDR_NITS) / hable(np.asarray(ceil_nits) / SDR_NITS), 0, 1)
    return nits2pq(m * SDR_NITS)


def ceil_variants(maxscl):
    return {
        "fallback 4.8x": np.full_like(maxscl, 4.8 * SDR_NITS, dtype=np.float64),
        "scene peak": np.maximum(pq2nits(maxscl), SDR_NITS),
    }


def load(split):
    d = np.load(CACHE / f"{split}.npz", allow_pickle=True)
    return R.drop_bars(d["X"]), d["y_hi"], d["y_sh"], d["y_g"], d["titles"]


# ---------------------------------------------------------------- check 1
PRIOR_86 = {
    "highlight": (0.12387, None),
    "shadow": (0.02495, None),
    "gamma": (0.12781, 89.3),
}


def check_drop_spline(head):
    Xtr, yh_tr, ys_tr, yg_tr, _ = load("train")
    Xva, yh_va, ys_va, yg_va, _ = load("val")
    keep = np.setdiff1d(np.arange(Xtr.shape[1]), SPLINE_IDX)
    Xtr, Xva = Xtr[:, keep], Xva[:, keep]
    log(f"features: {Xtr.shape[1]} (86 minus spline_km_0..7)")
    fn = {
        "highlight": (R.train_highlight, yh_tr, yh_va),
        "shadow": (R.train_shadow, ys_tr, ys_va),
        "gamma": (R.train_gamma, yg_tr, yg_va),
    }[head]
    out = fn[0](Xtr, fn[1], Xva, fn[2], n_trees=200)
    mae, da = out[-2], out[-1]
    p = PRIOR_86[head][0]
    log(
        f"RESULT {head}: MAE78 {mae:.5f} vs MAE86 {p:.5f}  ({100 * (mae - p) / p:+.2f}%)  acc78 {da}"
    )


# ---------------------------------------------------------------- check 2
def knots_to_256(km):
    xs = np.linspace(0, 1, 256)
    return np.stack([np.interp(xs, KNOT_X, r) for r in km]).astype(np.float32)


def check_mismatch():
    Xva, *_ = load("val")
    maxscl = Xva[:, 0].astype(np.float64)
    km = Xva[:, SPLINE_IDX].astype(np.float64)
    sh = np.load(CACHE / "val_pred_impr_sh.npy")
    g = np.load(CACHE / "val_pred_impr_g.npy")
    hi = np.load(CACHE / "val_pred_impr_hi.npy")
    sp256 = knots_to_256(km)
    adj = apply_adjustments_to_curve(sp256, sh, g, hi)
    idx = [round(k * 255 / 7) for k in range(8)]
    corr = np.abs(adj[:, idx] - sp256[:, idx])
    log(
        f"Output PQ differences at knot inputs (val, N={len(maxscl)}). 'in content' = knot x <= scene maxscl"
    )
    for name, ceil in ceil_variants(maxscl).items():
        hb = np.stack([hable_out_pq(KNOT_X[k], ceil) for k in range(8)], axis=1)
        gap = hb - km
        log(f"-- ceiling = {name}")
        log(
            "   knot  x_in   nits_in  |Hable-spline| med/p90  signed med   |ML corr| med/p90   in-content%"
        )
        for k in range(1, 8):
            inc = KNOT_X[k] <= maxscl
            log(
                f"   {k}   {KNOT_X[k]:.3f} {pq2nits(KNOT_X[k]):8.1f}   "
                f"{np.median(np.abs(gap[:, k])):.4f}/{np.percentile(np.abs(gap[:, k]), 90):.4f}"
                f"     {np.median(gap[:, k]):+.4f}     "
                f"{np.median(corr[:, k]):.4f}/{np.percentile(corr[:, k], 90):.4f}      {100 * inc.mean():5.1f}"
            )
        # content-weighted summary over in-content knots 1..5
        m = np.stack([KNOT_X[k] <= maxscl for k in range(1, 6)], axis=1)
        gg = np.abs(gap[:, 1:6])[m]
        cc = corr[:, 1:6][m]
        log(
            f"   in-content knots 1-5: median |gap| {np.median(gg):.4f} vs median |ML corr| {np.median(cc):.4f}"
            f"  -> ratio {np.median(gg) / max(np.median(cc), 1e-6):.2f}"
        )


# ---------------------------------------------------------------- check 3
def top_share(y_top, y_sub):
    return (y_top - y_sub) / np.maximum(y_top, 1e-4)


def build_new_target(split):
    X, y_hi, *_ = load(split)
    ga = np.load(CACHE / f"{split}_gold_anchors.npz")
    gold, xs = ga["gold"].astype(np.float64), ga["xs"].astype(np.float64)
    top, sub = xs[:, 8], xs[:, 9]
    ceil = ceil_variants(X[:, 0].astype(np.float64))["fallback 4.8x"]
    s_gold = top_share(gold[:, 8], gold[:, 9])
    s_hab = top_share(hable_out_pq(top, ceil), hable_out_pq(sub, ceil))
    t = s_gold - s_hab
    # share is ill-conditioned when the curve's value at the scene top is ~0
    # (very dark scenes) or the gold polynomial dips negative; exclude those.
    ok = (
        np.isfinite(t)
        & (gold[:, 8] > 0.10)
        & (gold[:, 9] >= 0.0)
        & (gold[:, 8] >= gold[:, 9])
    )
    return X, y_hi, gold, np.clip(t, -0.5, 0.5), ok


def check_hitarget():
    Xva, yhi_va, gold_va, t_va, ok_va = build_new_target("val")
    maxscl = Xva[:, 0]
    log("(a) current highlight target, val:")
    log(
        f"   spline at knots 6/7 == panel peak (0.5444±0.001): "
        f"{100 * (np.abs(Xva[:, 83] - PANEL_PQ) < 1e-3).mean():.1f}% / {100 * (np.abs(Xva[:, 84] - PANEL_PQ) < 1e-3).mean():.1f}%"
    )
    log(
        f"   scenes whose maxscl is below knot 6 input ({KNOT_X[6]:.3f} PQ, {pq2nits(KNOT_X[6]):.0f} nits): "
        f"{100 * (maxscl < KNOT_X[6]).mean():.1f}%"
    )
    log(
        f"   gold at knots 6/7 above panel peak: {100 * (gold_va[:, 6] > PANEL_PQ).mean():.1f}% / "
        f"{100 * (gold_va[:, 7] > PANEL_PQ).mean():.1f}%"
    )
    tau = 0.02
    log(
        f"   old target classes  crush/neutral/boost: "
        f"{100 * (yhi_va < -tau).mean():.1f}/{100 * (np.abs(yhi_va) <= tau).mean():.1f}/{100 * (yhi_va > tau).mean():.1f}%"
    )

    log(
        "(b) content-anchored target t = topshare(gold) - topshare(Hable), top=maxscl, sub=maxscl-0.1 PQ"
    )
    t, y_old = t_va[ok_va], yhi_va[ok_va]
    log(
        f"   valid {ok_va.mean() * 100:.1f}%   pct 5/25/50/75/95: {np.round(np.percentile(t, [5, 25, 50, 75, 95]), 4)}"
    )
    log(
        f"   classes (|t|>{tau}) less-rolloff/neutral/more-rolloff: "
        f"{100 * (t > tau).mean():.1f}/{100 * (np.abs(t) <= tau).mean():.1f}/{100 * (t < -tau).mean():.1f}%"
    )
    log(f"   corr(new, old target) = {np.corrcoef(t, y_old)[0, 1]:+.3f}")
    boost = y_old > tau
    log(
        f"   among old-'boost' scenes: new says less-rolloff {100 * (t[boost] > tau).mean():.1f}%, "
        f"more-rolloff {100 * (t[boost] < -tau).mean():.1f}%"
    )
    pi = np.load(CACHE / "val_pred_impr_hi.npy")[ok_va]
    pb = np.load(CACHE / "val_pred_base_hi.npy")[ok_va]
    log(
        f"   corr(new target, production highlight pred) = {np.corrcoef(t, pb)[0, 1]:+.3f}; "
        f"improved = {np.corrcoef(t, pi)[0, 1]:+.3f}"
    )

    Xtr, _, _, t_tr, ok_tr = build_new_target("train")
    reg = R.mkreg(200).fit(Xtr[ok_tr], t_tr[ok_tr], verbose=False)
    p = reg.predict(Xva[ok_va])
    mae, noop = np.abs(p - t).mean(), np.abs(np.median(t_tr[ok_tr]) - t).mean()
    log(
        f"   learnability (86 feat, 200 trees): val MAE {mae:.4f} vs constant {noop:.4f} "
        f"({100 * (mae - noop) / noop:+.1f}%), corr {np.corrcoef(p, t)[0, 1]:+.3f}"
    )
    imp = reg.get_booster().get_score(importance_type="gain")
    top5 = sorted(imp.items(), key=lambda kv: -kv[1])[:5]
    log(f"   top features (gain): {top5}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "drop_spline":
        check_drop_spline(sys.argv[2])
    elif cmd == "mismatch":
        check_mismatch()
    elif cmd == "hitarget":
        check_hitarget()
    else:
        raise SystemExit(__doc__)
    _ = xgb  # keep import explicit for environments that lazy-load
