"""
cache_stacked_features.py — one-time: build stacked (3-target) feature cache
Saves {X,y,d,tkey}_{train,val}.npz so the training script can skip the CSV load.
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

TRIM_TO_NITS = {"2081": 100, "2851": 600, "3079": 1000}
NITS_SCALE = 4095.0
GAMMA_LO, GAMMA_HI = 0.5, 1.5

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def build_X88(df):
    feats = [c for c in FEAT_COLS if c in df.columns]
    X = df[feats].values.astype(np.float32)
    N = len(df)
    top = df["top_bar_norm"].values.astype(np.float32).reshape(-1,1) if "top_bar_norm" in df.columns else np.zeros((N,1),dtype=np.float32)
    bot = df["bottom_bar_norm"].values.astype(np.float32).reshape(-1,1) if "bottom_bar_norm" in df.columns else np.zeros((N,1),dtype=np.float32)
    comp = (0.5444 / np.clip(df["maxscl"].values.astype(np.float32),1e-6,None)).astype(np.float32).reshape(-1,1)
    X = np.hstack([X, top, bot, comp]).astype(np.float32)
    assert X.shape[1] == 88
    return X

def stack_for_gamma(df):
    X_base = build_X88(df)
    xs, ys, tags = [], [], []
    for tkey in TRIM_TO_NITS:
        pw = df[f"trim_{tkey}_power"].values.astype(np.float32)
        valid = (pw >= 200) & (pw <= 4095)
        y = np.clip(2048.0 / np.where(valid, pw, 1.0), GAMMA_LO, GAMMA_HI).astype(np.float32)[valid]
        Xt = X_base[valid]
        tfeat = np.full((len(y),1), float(tkey)/NITS_SCALE, dtype=np.float32)
        Xt = np.hstack([Xt, tfeat]).astype(np.float32)
        xs.append(Xt); ys.append(y); tags.append(np.full(len(y), tkey))
    return np.vstack(xs), np.concatenate(ys), np.concatenate(tags)

def single_for_gamma(df, tkey="2081"):
    pw = df[f"trim_{tkey}_power"].values.astype(np.float32)
    valid = (pw >= 200) & (pw <= 4095)
    y = np.clip(2048.0 / np.where(valid, pw, 1.0), GAMMA_LO, GAMMA_HI).astype(np.float32)[valid]
    X = build_X88(df)[valid]
    # pad target_nits = 2081 so shape matches stacked (same model arch can be tested)
    tfeat = np.full((len(y),1), 2081/NITS_SCALE, dtype=np.float32)
    X = np.hstack([X, tfeat]).astype(np.float32)
    return X, y

data_dir = Path.home() / "mnt" / "unplugged-rk3588" / "TrainData"
out_dir  = Path.home() / "gamma_cache"
out_dir.mkdir(exist_ok=True)

for split in ("train","val"):
    log(f"Loading {split}...")
    t0 = time.time()
    df = pd.read_csv(data_dir / f"{split}_dataset.csv")
    log(f"  {len(df):,} rows in {time.time()-t0:.1f}s")

    log(f"  single-target (2081 only)...")
    X1, y1 = single_for_gamma(df)
    log(f"    shape {X1.shape}")
    np.savez_compressed(out_dir / f"{split}_single2081.npz", X=X1, y=y1)

    log(f"  stacked (all 3 targets)...")
    Xs, ys, tags = stack_for_gamma(df)
    log(f"    shape {Xs.shape}  classes: "
        f"crush={((ys-1)<-0.02).mean()*100:.0f}%  "
        f"neu={(np.abs(ys-1)<=0.02).mean()*100:.0f}%  "
        f"boost={((ys-1)>0.02).mean()*100:.0f}%")
    np.savez_compressed(out_dir / f"{split}_stacked.npz", X=Xs, y=ys, tkey=tags)

log("DONE")
