"""
save_ml_predictions.py — cache val-set predictions for baseline + improved heads.
  baseline : single XGBRegressor per head on 88 features (production-style)
  improved : decomposed heads from native/models_decomposed_86/*.pkl (86 features)
Writes comparison_cache/val_pred_{base,impr}_{hi,sh,g}.npy
"""
import pickle, time
from pathlib import Path
import numpy as np, xgboost as xgb

CACHE = Path.home() / "comparison_cache"
MODELS = Path.home() / "mnt" / "unplugged-rk3588" / "native" / "models_decomposed_86"
BAR_IDX = [85, 86]

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def mkreg(n=200):
    return xgb.XGBRegressor(tree_method="hist", device="cpu", n_estimators=n, max_depth=6,
        learning_rate=0.05, subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42)

def pred_3class(m, X):
    proba = m["clf"].predict_proba(X)
    mc = np.clip(m["reg_c"].predict(X), 0, -m["lo"])
    mb = np.clip(m["reg_b"].predict(X), 0,  m["hi"])
    cls = proba.argmax(1); mp = proba.max(1)
    hard = np.where(cls == 0, -mc, np.where(cls == 2, mb, 0.0))
    soft = proba[:, 2] * mb - proba[:, 0] * mc
    d = np.where(mp >= 0.55, hard, soft)
    return np.clip(m["center"] + d, m["center"] + m["lo"], m["center"] + m["hi"]).astype(np.float32)

def pred_2class(m, X):
    p = m["clf"].predict_proba(X)[:, 1]
    mag = np.clip(m["reg"].predict(X), 0, m["hi"])
    conf = (p >= 0.6) | (p <= 0.4)
    return np.where(conf, np.where(p >= 0.5, mag, 0.0), p * mag).astype(np.float32)

tr = np.load(CACHE / "train.npz", allow_pickle=True)
va = np.load(CACHE / "val.npz", allow_pickle=True)
keep = np.setdiff1d(np.arange(88), BAR_IDX)
Xva86 = va["X"][:, keep]

log("improved heads (86-feature decomposed pkls)...")
for head, key, fn in [("highlight", "hi", pred_3class), ("shadow", "sh", pred_2class), ("gamma", "g", pred_3class)]:
    with open(MODELS / f"{head}_decomp.pkl", "rb") as f:
        m = pickle.load(f)
    np.save(CACHE / f"val_pred_impr_{key}.npy", fn(m, Xva86))

log("baseline single regressors (88 features)...")
for key, y in [("hi", "y_hi"), ("sh", "y_sh"), ("g", "y_g")]:
    t0 = time.time()
    r = mkreg().fit(tr["X"], tr[y], verbose=False)
    np.save(CACHE / f"val_pred_base_{key}.npy", r.predict(va["X"]).astype(np.float32))
    log(f"  {key} done {time.time()-t0:.1f}s")
log("DONE")
