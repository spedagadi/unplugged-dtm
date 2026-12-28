"""
build_comparison_cache.py — one-time: features + all 3 head targets + titles
Saves a single compact npz so the comparison script can skip CSV load entirely.
"""
import time
from pathlib import Path
import numpy as np, pandas as pd

BASE_FEATURE_COLS_V2 = (["maxscl","average_maxrgb","fraction_bright_pixels"]
                        + [f"distrib_val_{i}" for i in range(3,9)])
SAT_3X3 = ([f"zone_mean_3x3_r{r}_c{c}" for r in range(3) for c in range(3)]
         + [f"zone_max_3x3_r{r}_c{c}"  for r in range(3) for c in range(3)])
SAT_5X5 = ([f"zone_mean_5x5_r{r}_c{c}" for r in range(5) for c in range(5)]
         + [f"zone_max_5x5_r{r}_c{c}"  for r in range(5) for c in range(5)])
SPLINE_KM = [f"spline_km_{i}" for i in range(8)]
FEAT_COLS = BASE_FEATURE_COLS_V2 + SAT_3X3 + SAT_5X5 + SPLINE_KM

COEF_SCALE = 1.0/(2**23)
MAX_SEGS = 8
INPUT_MAX = 1023.0
KNOT_INDICES = [round(k*255/7) for k in range(8)]
HIGHLIGHT_KNOTS = [6, 7]

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def build_X88(df):
    feats = [c for c in FEAT_COLS if c in df.columns]
    X = df[feats].values.astype(np.float32)
    N = len(df)
    top = (df["top_bar_norm"].values.astype(np.float32).reshape(-1,1)
           if "top_bar_norm" in df.columns else np.zeros((N,1),dtype=np.float32))
    bot = (df["bottom_bar_norm"].values.astype(np.float32).reshape(-1,1)
           if "bottom_bar_norm" in df.columns else np.zeros((N,1),dtype=np.float32))
    comp = (0.5444 / np.clip(df["maxscl"].values.astype(np.float32),1e-6,None)
           ).astype(np.float32).reshape(-1,1)
    return np.hstack([X, top, bot, comp]).astype(np.float32)

def eval_gold_at_knots(df):
    """Evaluate gold curve at the two highlight knot x values (0.859 and 1.0)."""
    xs = np.array([KNOT_INDICES[k]/255.0 for k in HIGHLIGHT_KNOTS], dtype=np.float32)
    N = len(df)
    out = np.full((N, len(xs)), np.nan, dtype=np.float32)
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
        except: continue
        if len(raw) < 2: continue
        pivots = np.cumsum(raw) / INPUT_MAX
        n_use = min(n_segs, len(pivots)-1, MAX_SEGS)
        ys = np.zeros(len(xs), dtype=np.float32); ok = True
        for j, x in enumerate(xs):
            s = 0
            for k in range(n_use):
                if x >= pivots[k]: s = k
            if orders[i, s] == 1:
                y = c0[i, s] + c1[i, s] * x
            else:
                y = c0[i, s] + c1[i, s] * x + c2[i, s] * x * x
            if not np.isfinite(y): ok = False; break
            ys[j] = y
        if ok:
            out[i] = ys; valid[i] = True
    return out, valid

def process(path, split):
    log(f"Loading {split} CSV...")
    df = pd.read_csv(path)
    log(f"  {len(df):,} rows")

    log("  Building X88 features...")
    X = build_X88(df)

    log("  Computing highlight target (gold − spline at knots 6,7)...")
    gold_hi, valid_hi = eval_gold_at_knots(df)
    spline_km = df[[f"spline_km_{i}" for i in range(8)]].values.astype(np.float32)
    spline_at_hi = spline_km[:, HIGHLIGHT_KNOTS]
    y_hi = np.clip((gold_hi - spline_at_hi).mean(axis=1), -0.30, 0.50).astype(np.float32)

    log("  Computing shadow target (lift_delta + shadow_crush)...")
    raw_offset = df["trim_2081_offset"].fillna(2048.0).values.astype(np.float32)
    shadow_dev = df["shadow_dev"].fillna(0.0).values.astype(np.float32)
    lift_delta = np.maximum(0, raw_offset - 2048) / (2269 - 2048)
    shadow_crush = np.clip(np.maximum(0, -shadow_dev) / 0.10, 0, 1)
    y_sh = np.clip((lift_delta*0.6 + shadow_crush*0.4)*0.4, 0, 0.40).astype(np.float32)

    log("  Computing gamma target (2048 / trim_2081_power)...")
    power = df["trim_2081_power"].values.astype(np.float32)
    valid_g = (power >= 200) & (power <= 4095)
    y_g = np.clip(2048.0 / np.where(valid_g, power, 1.0), 0.5, 1.5).astype(np.float32)

    # Combined validity mask: highlight needs gold, gamma needs valid power
    valid = valid_hi & valid_g & np.isfinite(X).all(axis=1)
    log(f"  valid rows: {valid.sum():,}/{len(df):,}")

    titles = df["title_key"].values.astype(str)
    return X[valid], y_hi[valid], y_sh[valid], y_g[valid], titles[valid]

data_dir = Path.home() / "mnt" / "unplugged-rk3588" / "TrainData"
out_dir  = Path.home() / "comparison_cache"
out_dir.mkdir(exist_ok=True)

for split in ("train","val"):
    X, yH, yS, yG, titles = process(data_dir / f"{split}_dataset.csv", split)
    np.savez_compressed(out_dir / f"{split}.npz",
                        X=X, y_hi=yH, y_sh=yS, y_g=yG, titles=titles)
    log(f"  wrote {out_dir / f'{split}.npz'}  shapes X={X.shape}")

log("DONE")
