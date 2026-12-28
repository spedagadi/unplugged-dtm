# TrainData

Corpus for the whitepaper: 24 Dolby Vision series, 146,843 scene rows —
110,765 training rows and 36,078 validation rows. Each row has 441 columns.

The two CSV files are **release assets** (too large for the git repository):

| File | Rows | Size | SHA-256 |
|---|---|---|---|
| `train_dataset.csv` | 110,765 | 789,597,577 bytes | `546A9EDE12462F2F5D2D873A43D0D08C0F99333F541AD224E874C2419C056D57` |
| `val_dataset.csv` | 36,078 | 256,518,192 bytes | `AB76DCB7A5FFFB307E5E649B42256C24C8C101106215FABD018DDFCE7443FB7E` |

Download:

- https://github.com/spedagadi/unplugged-dtm/releases/download/v1.0/train_dataset.csv
- https://github.com/spedagadi/unplugged-dtm/releases/download/v1.0/val_dataset.csv

## Columns (high level)

- **Identity and timing:** `title_key`, `episode`, `scene_id`, `start_frame`,
  `end_frame`, `n_frames`, `rep_frame`, `pts_time`, `split`, `cell`.
  Titles and episodes are anonymized: `title_key` is `title_01`…`title_24`,
  and `episode` is `title_XX_epYY` (same mapping across train and val).
- **Targets and Dolby Vision metadata:** `shadow_dev`, `midtone_dev`,
  `highlight_dev`; `l1_min_pq`, `l1_max_pq`, `l1_avg_pq`; the reshaping
  polynomial (`poly_*`, `seg0_*`…`seg7_*`) and libplacebo spline columns
  (`spline_*`, 286 columns); 100-nit trim columns (`trim_*`); chroma/saturation
  trims (`sat_*`).
- **Pixel-statistics features:** scene light and distribution columns
  (`maxscl`, `fraction_bright_pixels`, `distrib_*`), zone statistics
  (`zone_*`, 68 columns), compression strength, and bar heights (`top_*`,
  `bottom_*`). The shipping 86-feature contract drops the two bar-height
  features (see `native/ml/pl_ml_features.h`).

## Paths expected by the scripts

The scripts read the two files from per-workstation locations and write
intermediate caches next to `$HOME`:

- **Generation-2 / analysis scripts** (e.g. `train_xgb_*_decomposed.py`,
  `build_comparison_cache.py`, `cache_hable_alignment.py`,
  `validate_specular_signal.py`, `perceptual_headroom.py`) default to
  `~/mnt/unplugged-rk3588/TrainData/{train,val}_dataset.csv`; several accept
  `--data-dir` to override. `build_comparison_cache.py` writes
  `~/comparison_cache/{train,val}.npz`, which later scripts read.
- **Generation-1 scripts** (`train_xgb_highlight_model.py`,
  `train_xgb_shadow_model.py`, `train_xgb_l2_power.py`) read
  `F:/DTMModelData/{train,val}/{train,val}_dataset.csv`.
- `export_decomposed_heads_v2.py` and `retrain_all_heads_no_bars.py` default
  their output directory to `~/mnt/unplugged-rk3588/native/models_decomposed_86`.

For example, to provide the data at the Generation-2 default location:

```sh
mkdir -p ~/mnt/unplugged-rk3588/TrainData
ln -s /path/to/train_dataset.csv ~/mnt/unplugged-rk3588/TrainData/train_dataset.csv
ln -s /path/to/val_dataset.csv   ~/mnt/unplugged-rk3588/TrainData/val_dataset.csv
```