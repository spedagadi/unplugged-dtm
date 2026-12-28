"""
chroma_ceiling_check.py — Where does the signal for chroma trims live?
======================================================================
Three regressions per target (trim_2081_chroma, _sat_gain, _ms_weight):

  A) BASELINE   : 88 pixel features only              → pixel-only ceiling
  B) +TITLE_MEAN: 88 + per-title mean of this trim    → "if we knew title" ceiling
                  (computed on TRAIN only; applied to both splits — this is
                  title-identity leakage by design, to measure the ceiling)
  C) +TITLE_1H  : 88 + 24 one-hot title indicators    → raw title identity

Targets are modelled as DELTAS from neutral=2048 to center around 0.
"""
import time
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb

BASE_FEATURE_COLS_V2 = (["maxscl","average_maxrgb","fraction_bright_pixels"]
                        + [f"distrib_val_{i}" for i in range(3,9)])
SAT_3X3 = ([f"zone_mean_3x3_r{r}_c{c}" for r in range(3) for c in range(3)]
         + [f"zone_max_3x3_r{r}_c{c}"  for r in range(3) for c in range(3)])
SAT_5X5 = ([f"zone_mean_5x5_r{r}_c{c}" for r in range(5) for c in range(5)]
         + [f"zone_max_5x5_r{r}_c{c}"  for r in range(5) for c in range(5)])
SPLINE_KM = [f"spline_km_{i}" for i in range(8)]
FEAT_COLS = BASE_FEATURE_COLS_V2 + SAT_3X3 + SAT_5X5 + SPLINE_KM

NEUTRAL = 2048.0
TARGETS = ["trim_2081_chroma", "trim_2081_sat_gain", "trim_2081_ms_weight"]

def log(m=""): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def build_base_X(df):
    feats = [c for c in FEAT_COLS if c in df.columns]
    X = df[feats].values.astype(np.float32)
    N = len(df)
    top = (df["top_bar_norm"].values.astype(np.float32).reshape(-1,1)
           if "top_bar_norm" in df.columns else np.zeros((N,1),dtype=np.float32))
    bot = (df["bottom_bar_norm"].values.astype(np.float32).reshape(-1,1)
           if "bottom_bar_norm" in df.columns else np.zeros((N,1),dtype=np.float32))
    comp = (0.5444 / np.clip(df["maxscl"].values.astype(np.float32), 1e-6, None)
            ).astype(np.float32).reshape(-1,1)
    X = np.hstack([X, top, bot, comp])
    assert X.shape[1] == 88, X.shape
    return X

def make_xgb(n=400, d=6, lr=0.05):
    return xgb.XGBRegressor(
        tree_method="hist", device="cpu",
        n_estimators=n, max_depth=d, learning_rate=lr,
        subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42,
    )

def score(y_true, y_pred):
    mae  = float(np.abs(y_pred - y_true).mean())
    corr = float(np.corrcoef(y_pred, y_true)[0,1]) if y_true.std() > 0 else float("nan")
    denom = max(1e-9, float(((y_true - y_true.mean())**2).mean()))
    r2    = 1.0 - float(((y_pred - y_true)**2).mean()) / denom
    return mae, corr, float(r2)

def main():
    data_dir = Path.home() / "mnt" / "unplugged-rk3588" / "TrainData"
    log("Loading train...")
    tr = pd.read_csv(data_dir / "train_dataset.csv")
    log(f"  {len(tr):,} rows")
    log("Loading val...")
    va = pd.read_csv(data_dir / "val_dataset.csv")
    log(f"  {len(va):,} rows")

    X_tr = build_base_X(tr)
    X_va = build_base_X(va)
    title_tr = tr["title_key"].values
    title_va = va["title_key"].values

    # One-hot title encoding (same 24 titles in both splits)
    all_titles = sorted(set(title_tr) | set(title_va))
    title_to_idx = {t: i for i, t in enumerate(all_titles)}
    T = len(all_titles)
    log(f"Titles: {T}")

    oh_tr = np.zeros((len(tr), T), dtype=np.float32)
    oh_va = np.zeros((len(va), T), dtype=np.float32)
    for i, t in enumerate(title_tr): oh_tr[i, title_to_idx[t]] = 1.0
    for i, t in enumerate(title_va): oh_va[i, title_to_idx[t]] = 1.0

    results = []
    for tgt in TARGETS:
        log(f"\n============================================================")
        log(f"TARGET: {tgt}")
        log(f"============================================================")

        y_tr = (tr[tgt].fillna(NEUTRAL).values.astype(np.float32) - NEUTRAL)
        y_va = (va[tgt].fillna(NEUTRAL).values.astype(np.float32) - NEUTRAL)
        log(f"  Train delta: mean={y_tr.mean():+.1f}  std={y_tr.std():.1f}")
        log(f"  Val   delta: mean={y_va.mean():+.1f}  std={y_va.std():.1f}")

        # ---- A: Baseline (pixel features only)
        log("  [A] Baseline (88 pixel features)...")
        t0 = time.time()
        m_a = make_xgb().fit(X_tr, y_tr, verbose=False)
        y_pred = m_a.predict(X_va)
        mae_a, corr_a, r2_a = score(y_va, y_pred)
        log(f"      MAE={mae_a:.2f}  corr={corr_a:+.3f}  R²={r2_a:+.3f}  ({time.time()-t0:.1f}s)")

        # ---- B: + per-title-mean of this trim (computed from TRAIN only)
        log("  [B] + title_mean (train-only leakage, measures 'if we knew title')...")
        tmean = pd.Series(y_tr).groupby(title_tr).mean()  # train-set mean per title
        overall_mean = float(y_tr.mean())
        tmean_tr = np.array([tmean.get(t, overall_mean) for t in title_tr], dtype=np.float32).reshape(-1,1)
        tmean_va = np.array([tmean.get(t, overall_mean) for t in title_va], dtype=np.float32).reshape(-1,1)
        X_tr_b = np.hstack([X_tr, tmean_tr])
        X_va_b = np.hstack([X_va, tmean_va])
        t0 = time.time()
        m_b = make_xgb().fit(X_tr_b, y_tr, verbose=False)
        y_pred = m_b.predict(X_va_b)
        mae_b, corr_b, r2_b = score(y_va, y_pred)
        log(f"      MAE={mae_b:.2f}  corr={corr_b:+.3f}  R²={r2_b:+.3f}  ({time.time()-t0:.1f}s)")

        # ---- C: + 24 one-hot title indicators
        log("  [C] + 24 one-hot title indicators (raw identity)...")
        X_tr_c = np.hstack([X_tr, oh_tr])
        X_va_c = np.hstack([X_va, oh_va])
        t0 = time.time()
        m_c = make_xgb().fit(X_tr_c, y_tr, verbose=False)
        y_pred = m_c.predict(X_va_c)
        mae_c, corr_c, r2_c = score(y_va, y_pred)
        log(f"      MAE={mae_c:.2f}  corr={corr_c:+.3f}  R²={r2_c:+.3f}  ({time.time()-t0:.1f}s)")

        # ---- Floor: predict title-mean constant
        y_pred = tmean_va.ravel()
        mae_const, corr_const, r2_const = score(y_va, y_pred)

        results.append((tgt, mae_a, corr_a, mae_b, corr_b, mae_c, corr_c, mae_const, corr_const))

    print("\n" + "="*95)
    print("SUMMARY — chroma/sat/ms-weight: where does the signal live?")
    print("="*95)
    print(f"  {'Target':<22s} | {'A pixel-only':>14s}  | {'B +title_mean':>15s}  | {'C +title 1-hot':>16s}  | {'const=title_mean':>18s}")
    print(f"  {'':<22s} | {'MAE':>6s} {'corr':>6s}  | {'MAE':>6s} {'corr':>6s}  | {'MAE':>6s} {'corr':>6s}   | {'MAE':>7s} {'corr':>6s}")
    print("  " + "-"*93)
    for (tgt, mA, cA, mB, cB, mC, cC, mK, cK) in results:
        print(f"  {tgt:<22s} | {mA:6.2f} {cA:+6.3f}  | {mB:6.2f} {cB:+6.3f}  | "
              f"{mC:6.2f} {cC:+6.3f}   | {mK:7.2f} {cK:+6.3f}")

if __name__ == "__main__":
    main()
