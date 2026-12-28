"""
count_shadow_deepen.py — how often does the colourist LOWER the blacks?

The production shadow target uses max(0, trim_2081_offset - 2048), so any
100-nit trim with offset < 2048 (blacks pushed down) is clipped to zero.
This script measures how much "deepen" intent the corpus contains.

Reports, per split:
  * offset distribution (raw codes, 2048 = neutral)
  * share of scenes lift / neutral / deepen at several dead-bands
  * deepen share by scene brightness (average_maxrgb tertiles)
  * per-title deepen share (top / bottom)
  * co-movement with trim power and slope (is "deepen" part of an S-curve?)

Usage: python count_shadow_deepen.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path.home() / "mnt" / "unplugged-rk3588" / "TrainData"
COLS = [
    "title_key",
    "average_maxrgb",
    "maxscl",
    "trim_2081_offset",
    "trim_2081_slope",
    "trim_2081_power",
    "shadow_dev",
]
NEUTRAL = 2048.0


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def report(split):
    path = DATA_DIR / f"{split}_dataset.csv"
    head = pd.read_csv(path, nrows=0).columns
    df = pd.read_csv(path, usecols=[c for c in COLS if c in head])
    off = df["trim_2081_offset"].astype(float)
    ok = off.notna()
    df, off = df[ok], off[ok]
    d = off - NEUTRAL
    log(
        f"== {split}: {len(df):,} scenes with a 100-nit offset ({100 * ok.mean():.1f}% of rows)"
    )
    log(
        f"   offset pct 1/5/25/50/75/95/99: {np.percentile(off, [1, 5, 25, 50, 75, 95, 99]).round(1)}"
    )
    log(f"   exactly neutral (2048): {100 * (d == 0).mean():.1f}%")
    for band in (0, 8, 22, 44):
        log(
            f"   dead-band ±{band:>2}: lift {100 * (d > band).mean():5.1f}%  "
            f"neutral {100 * (d.abs() <= band).mean():5.1f}%  deepen {100 * (d < -band).mean():5.1f}%"
        )
    deep = d < -22
    log(
        f"   deepen magnitude (codes below 2048, dead-band 22): pct 50/90/99 = "
        f"{np.percentile(-d[deep], [50, 90, 99]).round(1) if deep.any() else 'n/a'}"
    )

    t = pd.qcut(df["average_maxrgb"], 3, labels=["dark", "mid", "bright"])
    for lab in ("dark", "mid", "bright"):
        m = t == lab
        log(
            f"   {lab:>6} scenes: deepen {100 * deep[m].mean():5.1f}%  lift {100 * (d[m] > 22).mean():5.1f}%"
        )

    pt = deep.groupby(df["title_key"]).mean().sort_values()
    log(f"   titles: {len(pt)}; deepen share median {100 * pt.median():.1f}%")
    log(
        "   most deepen: "
        + ", ".join(f"{k}={100 * v:.0f}%" for k, v in pt.tail(5)[::-1].items())
    )
    log(
        "   least deepen: "
        + ", ".join(f"{k}={100 * v:.0f}%" for k, v in pt.head(5).items())
    )

    if "trim_2081_power" in df and "trim_2081_slope" in df:
        p = df["trim_2081_power"].astype(float) - NEUTRAL
        s = df["trim_2081_slope"].astype(float) - NEUTRAL
        log(
            f"   among deepen scenes: power>neutral {100 * (p[deep] > 22).mean():.1f}%, "
            f"slope>neutral {100 * (s[deep] > 22).mean():.1f}%  (S-curve if both high)"
        )
        log(
            f"   corr(offset, power) {np.corrcoef(d, p.fillna(0))[0, 1]:+.3f}  "
            f"corr(offset, slope) {np.corrcoef(d, s.fillna(0))[0, 1]:+.3f}"
        )
    if "shadow_dev" in df:
        sd = df["shadow_dev"].astype(float)
        log(
            f"   shadow_dev<0 among deepen: {100 * (sd[deep] < 0).mean():.1f}% "
            f"(current target turns shadow_dev<0 into a LIFT)"
        )


if __name__ == "__main__":
    for s in ("train", "val"):
        report(s)
