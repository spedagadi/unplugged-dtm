"""
train_xgb_shadow_signed.py — 3-class shadow head: lift / neutral / deepen.

The production shadow target keeps only lifts (max(0, offset - 2048)). This
head keeps the sign of the 100-nit trim offset so the model can also learn
"push the dark band down" decisions.

Signed target (dimensionless, same scale on both sides):
    s = clip((trim_2081_offset - 2048) / 221, -1, 1) * 0.40
    lift side 0..+0.40 matches the production lift scale (2269 - 2048 = 221
    codes -> 0.40); deepen side 0..-0.40 uses the same code span.

Structure mirrors the highlight/gamma decomposed heads:
    3-class classifier (deepen / neutral / lift, tau) + 2 magnitude regressors,
    gated inference (hard if max prob >= 0.55, else soft expectation).
Features: 86-feature contract (no letterbox bars).

Usage: python train_xgb_shadow_signed.py [n_trees]
Writes: native/models_shadow_signed/ (pkl) and a results log line.
"""

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import retrain_all_heads_no_bars as R
from build_comparison_cache_cols import FEAT_COLS

DATA_DIR = Path.home() / "mnt" / "unplugged-rk3588" / "TrainData"
OUT = Path(__file__).resolve().parents[2] / "native" / "models_shadow_signed"
DEEP, NEU, LIFT = 0, 1, 2
TAU, SCALE, SPAN = 0.02, 0.40, 221.0


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load(split):
    path = DATA_DIR / f"{split}_dataset.csv"
    head = pd.read_csv(path, nrows=0).columns
    use = [c for c in FEAT_COLS + ["trim_2081_offset", "title_key"] if c in head]
    df = pd.read_csv(path, usecols=use)
    feats = [c for c in FEAT_COLS if c in df.columns]
    X = df[feats].values.astype(np.float32)
    comp = (0.5444 / np.clip(df["maxscl"].values, 1e-6, None)).astype(np.float32)[
        :, None
    ]
    X = np.hstack([X, comp])  # 85 base + compression strength = 86 (no bars)
    off = df["trim_2081_offset"].values.astype(np.float64)
    ok = np.isfinite(off) & np.isfinite(X).all(axis=1)
    # Titles whose 100-nit offset is 2048 in every scene carry no authored
    # trim: treat as missing, not as "neutral intent".
    untrimmed = df.groupby("title_key")["trim_2081_offset"].transform("nunique") <= 1
    untrimmed &= df["trim_2081_offset"] == 2048
    log(
        f"  {split}: dropping {int(untrimmed.sum()):,} rows from untrimmed titles "
        f"{sorted(df.loc[untrimmed, 'title_key'].unique())}"
    )
    ok &= ~untrimmed.values
    y = (np.clip((off - 2048.0) / SPAN, -1, 1) * SCALE).astype(np.float32)
    if X.shape[1] != 86:
        raise SystemExit(f"expected 86 features, got {X.shape[1]}")
    return X[ok], y[ok], df["title_key"].values[ok]


def to_cls(y):
    return np.where(y < -TAU, DEEP, np.where(y > TAU, LIFT, NEU)).astype(np.int32)


def predict(models, X):
    clf, reg_d, reg_l = models
    p = clf.predict_proba(X)
    md = np.clip(reg_d.predict(X), 0, SCALE)
    ml = np.clip(reg_l.predict(X), 0, SCALE)
    c, mp = p.argmax(1), p.max(1)
    hard = np.where(c == DEEP, -md, np.where(c == LIFT, ml, 0.0))
    soft = p[:, LIFT] * ml - p[:, DEEP] * md
    return np.where(mp >= 0.55, hard, soft).astype(np.float32), p


def main(n):
    Xtr, ytr, _ = load("train")
    Xva, yva, tva = load("val")
    ctr, cva = to_cls(ytr), to_cls(yva)
    log(
        f"train {len(ytr):,}  classes deepen/neutral/lift "
        f"{np.bincount(ctr, minlength=3) / len(ctr) * 100}"
    )
    log(f"val   {len(yva):,}  classes {np.bincount(cva, minlength=3) / len(cva) * 100}")

    clf = R.mkclf3(n).fit(Xtr, ctr, verbose=False)
    reg_d = R.mkreg(n).fit(Xtr[ctr == DEEP], -ytr[ctr == DEEP], verbose=False)
    reg_l = R.mkreg(n).fit(Xtr[ctr == LIFT], ytr[ctr == LIFT], verbose=False)
    pred, proba = predict((clf, reg_d, reg_l), Xva)

    mae = np.abs(pred - yva).mean()
    lift_only = np.clip(pred, 0, None)  # what a lift-only head could express
    log(
        f"signed head  MAE {mae:.4f}  (lift-only clip of same preds {np.abs(lift_only - yva).mean():.4f}, "
        f"constant-zero {np.abs(yva).mean():.4f})"
    )
    log(f"class acc {(proba.argmax(1) == cva).mean() * 100:.1f}%")
    for k, name in ((DEEP, "deepen"), (NEU, "neutral"), (LIFT, "lift")):
        m = cva == k
        if m.any():
            log(
                f"   true {name:>7}: n={m.sum():6d}  pred mean {pred[m].mean():+.3f}  "
                f"target mean {yva[m].mean():+.3f}  recall {(proba.argmax(1)[m] == k).mean() * 100:.1f}%"
            )
    worst = pd.Series(np.abs(pred - yva)).groupby(tva).mean().sort_values().tail(5)
    log("   worst titles: " + ", ".join(f"{k}={v:.3f}" for k, v in worst.items()))

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "shadow_signed.pkl", "wb") as f:
        pickle.dump(
            {
                "clf": clf,
                "reg_deepen": reg_d,
                "reg_lift": reg_l,
                "tau": TAU,
                "scale": SCALE,
                "span": SPAN,
                "n_features": 86,
            },
            f,
        )
    log(f"saved {OUT / 'shadow_signed.pkl'}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
