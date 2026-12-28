# Credits and third-party notices

| Component | Terms | Where |
|---|---|---|
| Unplugged DTM code and trained models | Original project work, GPL-3.0-only, [LICENSE](LICENSE) | `native/`, `libplacebo/ml/`, model files |
| libplacebo | LGPL-2.1-or-later; libplacebo contributors | Adapted/mirrored pieces noted in source comments: `native/ml/plxgb.{h,cpp}` (on-disk model layout from libplacebo's `src/ml_model.c`), `native/ml/scene_state.cpp` (colour constants), `native/render/fused_shader.h` (Dolby Vision / colour matrix maths). libplacebo itself is not vendored in this repository. |
| Hable filmic curve | John Hable, "Filmic Tonemapping Operators" (2010) | Fixed base curve implemented in `native/render/grade_controller.cpp` and `native/render/fused_shader.h`. |
| Whitepaper | © 2026 fossunplugged@gmail.com | `whitepaper.pdf` |

The dataset contains scene-level pixel statistics and Dolby Vision metadata
targets derived from 24 titles; no video frames are included.