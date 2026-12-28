"""Column lists shared by cache scripts (import-safe; no side effects)."""

BASE = ["maxscl", "average_maxrgb", "fraction_bright_pixels"] + [
    f"distrib_val_{i}" for i in range(3, 9)
]
SAT_3X3 = [f"zone_mean_3x3_r{r}_c{c}" for r in range(3) for c in range(3)] + [
    f"zone_max_3x3_r{r}_c{c}" for r in range(3) for c in range(3)
]
SAT_5X5 = [f"zone_mean_5x5_r{r}_c{c}" for r in range(5) for c in range(5)] + [
    f"zone_max_5x5_r{r}_c{c}" for r in range(5) for c in range(5)
]
SPLINE_KM = [f"spline_km_{i}" for i in range(8)]
FEAT_COLS = BASE + SAT_3X3 + SAT_5X5 + SPLINE_KM

MAX_SEGS = 8
POLY_COLS = ["poly_num_segs", "poly_pivots"] + [
    f"seg{s}_{k}" for s in range(MAX_SEGS) for k in ("order", "c0", "c1", "c2")
]
