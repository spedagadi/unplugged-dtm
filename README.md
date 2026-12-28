# Unplugged DTM — learned scene-adaptive tone mapping for HDR10

Companion repository for the whitepaper **"Unplugged dynamic tone mapping: ML
models whitepaper"** (28 December 2026, fossunplugged@gmail.com):
[whitepaper.pdf](whitepaper.pdf).

Unplugged maps HDR10 (PQ) video to SDR and low-brightness displays with a fixed
filmic base curve (Hable) plus small, per-scene corrections predicted by
gradient-boosted trees. The models are trained on the colour-grading metadata
of 24 Dolby Vision titles so the same kind of decision can be made for content
that carries no metadata, including an HDMI PQ input. Generation 1 uses three
regressors (highlight rolloff, shadow recovery, midtone gamma) on 88 features;
generation 2 splits each region into a direction classifier plus conditional
magnitude regressors and adds a micro-contrast strength head, on the 86-feature
active-picture contract (87 for MC). Models ship as `.plxgb` files evaluated by
a dependency-free C++ layer for the Rockchip RK3588.

This repository contains the code, models and dataset manifest referenced by the
paper. Paths are relative to the repository root and match the paper's appendix
(`libplacebo/ml/...`, `native/ml/...`, `native/render/...`,
`native/models_decomposed_86/...`), so every path in the paper resolves here.

## Contents

| Path | What it is |
|---|---|
| `whitepaper.pdf` | The paper (14 pp., 28 Dec 2026). |
| `libplacebo/ml/` | Training and analysis scripts (Gen 1, Gen 2 decomposed heads, gamma-nits conditioning, MC strength, experimental specular head, evaluation/diagnostics and their local helper modules). See the appendix table in the paper. |
| `native/ml/` | C++ inference layer: `plxgb.{h,cpp}`, `pl_ml_decomposed.{h,cpp}`, `pl_ml_features.h`, `test_decomposed_parity.cpp`, `HANDOFF_ML.md`, `SHADOW_DEEPEN_PATCH.md`; plus the supporting headers/sources used by the renderer integration (`scene_state.*`, `grade_solve.*`). |
| `native/models_decomposed_86/` | Shipping candidate Gen-2 heads: `.plxgb` trees, manifests, test vectors (`heads_manifest.json` lists the heads). |
| `native/models/` | Gen-1 production models: `xgb_highlight_rolloff.plxgb`, `xgb_shadow_recovery.plxgb`, `xgb_gamma_model.plxgb`. |
| `native/render/` | Renderer integration referenced by the paper: `auto_grade.*`, `grade_controller.*`, `fused_shader.h`. |
| `TrainData/README.md` | Dataset schema and download links. The raw CSV files are release assets, not tracked in git. |

## C++ vs Python parity test

`native/ml/test_decomposed_parity.cpp` builds with plain C++17 and no external
dependencies. From the repository root:

```sh
g++ -std=c++17 -O2 -o /tmp/test_decomposed_parity \
    native/ml/test_decomposed_parity.cpp \
    native/ml/pl_ml_decomposed.cpp native/ml/plxgb.cpp
/tmp/test_decomposed_parity native/models_decomposed_86
```

It checks the C++ predictions against the Python test vectors for every head in
`native/models_decomposed_86/` (highlight, shadow, gamma, mc_strength) and
prints PASS/FAIL per head and a total failure count.

## Datasets

The corpus is 24 Dolby Vision series, 146,843 scene rows: 110,765 training rows
and 36,078 validation rows, 441 columns per row. The two CSVs are published as
release assets. Titles and episodes are anonymized (`title_01`…`title_24`, and
per-title episode ids):

| File | Size | SHA-256 | Download |
|---|---|---|---|
| `train_dataset.csv` | 789,597,577 bytes | `546A9EDE12462F2F5D2D873A43D0D08C0F99333F541AD224E874C2419C056D57` | https://github.com/spedagadi/unplugged-dtm/releases/download/v1.0/train_dataset.csv |
| `val_dataset.csv` | 256,518,192 bytes | `AB76DCB7A5FFFB307E5E649B42256C24C8C101106215FABD018DDFCE7443FB7E` | https://github.com/spedagadi/unplugged-dtm/releases/download/v1.0/val_dataset.csv |

See [TrainData/README.md](TrainData/README.md) for the column layout and the
paths the scripts expect by default.

## Reproducing the main numbers

1. Build the caches: `python build_comparison_cache.py`.
2. Retrain the 86-feature heads: `python retrain_all_heads_no_bars.py`.
3. Export: `python export_decomposed_heads_v2.py`.
4. Check parity: build and run `native/ml/test_decomposed_parity.cpp` against
   `native/models_decomposed_86/`.
5. Metrics: `python save_ml_predictions.py`, then `python perceptual_headroom.py`.

## Licence

The code and trained models in this repository are licensed under
GPL-3.0-only — see [LICENSE](LICENSE). Third-party credits and adapted-code
notices are in [THIRD-PARTY.md](THIRD-PARTY.md). The whitepaper is © 2026
fossunplugged@gmail.com.