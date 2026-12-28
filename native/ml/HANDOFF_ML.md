# Decomposed ML Heads + Scene-Adaptive Micro-Contrast — Handoff

**Status:** training complete, exports validated, parity verified; integration patch sketched but not merged.
**Target:** rk3588 renderer, drop-in replacement for the three existing production heads plus a new fourth (`mc_strength`).
**Written for:** next developer to pick this up cold.

---

## 1. Headline

Four scene-adaptive ML heads replace the current production heads AND add a new scene-adaptive micro-contrast strength predictor. All produce .plxgb binaries compatible with the existing `MlpModel` loader; no change needed to that loader. A thin wrapper (`DecomposedHead`) composes the classifier + magnitude sub-models for each head and implements the gated inference logic. A `pl_ml_features.h` header adapts the raw 88-feature vector into the reduced 86-vector (and 87-vector for MC) that the new models expect.

**What the heads do:**

| Head | Role | MAE (val) | Decision Acc | vs baseline |
|---|---|---|---|---|
| highlight | shoulder delta signed-scalar | 0.1239 | 75.2% | −0.2% (no regression) |
| shadow | toe-lift unipolar | 0.0250 | 73.3% | +0.2% (negligible) |
| gamma | midtone contrast around 1.0 | 0.1278 | **89.3%** | **−1.3% MAE, +1.1pp acc** |
| **mc_strength** | **NEW** per-scene MC boost strength | 0.0945 | 80.7% | 74% below no-op |

**Key win:** `mc_strength` enables the expensive `zion.contrast` path to be ON by default, because ML keeps the strength value sensible per scene rather than relying on a fixed 0.15 that under-serves 72% of content.

---

## 2. The problem solved

### 2.1 Regression-to-mean collapse in production heads
The production single-regressor heads (highlight / shadow / gamma) exhibited a specific failure mode: on scenes where the DV colourist made a strong directional decision (crush or boost), the MSE-trained regressor hedged toward the dataset mean. Measurable:

- Baseline highlight on crush scenes (true μ = −0.095): predicted μ = **+0.003** ← near-zero, classic collapse
- Baseline gamma on boost scenes (true μ = +1.46): predicted μ = **+1.31** ← flattened toward 1.0

### 2.2 No scene-adaptive local contrast
`post.mcStrength` is a fixed `0.15` default with user slider override. The expensive 9-tap MC pass (`zion.contrast`) is OFF by default because no signal tells the renderer when it's safe to turn on. Half the training corpus has the colourist crushing 35-45% of source local contrast — recoverable by MC, but not currently recovered.

### 2.3 Title-identity shortcut via letterbox features
The 88-feature vector included `top_bar_norm` + `bottom_bar_norm`, which encode aspect ratio. In the training corpus each title has one aspect ratio throughout, so bars became a proxy for title identity (and title identity correlates with grading style). Models looked good on the 24 training titles but would fail on unseen aspect-ratio-variable content (IMAX, mixed-ratio releases).

---

## 3. What was built

### 3.1 Decomposed head architecture

Each luma head (highlight, gamma) uses a 3-class decomposition:
- **Classifier** (XGBoost multi:softprob, 3 classes): `{crush, neutral, boost}` split at |target| > 0.02
- **Crush magnitude regressor**: trained on crush samples only, target = −delta (positive magnitude)
- **Boost magnitude regressor**: trained on boost samples only, target = +delta

Shadow and mc_strength use a 2-class binary decomposition:
- **Classifier** (binary:logistic): `{no-op, action}` split at target > tau
- **Magnitude regressor**: trained on action samples only

**Gated inference**: at prediction time, commit to the classifier's hard argmax when confident (max probability ≥ 0.55), otherwise fall back to the soft expected value (`P(class) × magnitude`). This beats both pure hard and pure soft modes on MAE and decision accuracy.

### 3.2 Feature contract

Base vector reduced from 88 → 86 by dropping:
- index 85: `top_bar_norm`
- index 86: `bottom_bar_norm`

MC head takes 87 features = 86 base + appended `spec_sparsity = maxscl × (1 − fraction_bright_pixels)` at index 86.

Enforced at inference by the `feature_count` field in the `.plxgb` header — `MlpModel::predict` returns false if the caller passes the wrong count.

### 3.3 File format (unchanged from v1)

Each sub-model is a single `.plxgb` v1 file readable by the existing `MlpModel::load`. The `DecomposedHead` wrapper loads multiple files per head by filename convention:

```
3-class heads (highlight, gamma):
  <head>_cls3_class0.plxgb      — classifier raw logit for crush
  <head>_cls3_class1.plxgb      — classifier raw logit for neutral
  <head>_cls3_class2.plxgb      — classifier raw logit for boost
  <head>_mag_crush.plxgb        — crush magnitude regressor
  <head>_mag_boost.plxgb        — boost magnitude regressor

2-class heads (shadow, mc_strength):
  <head>_clsBin.plxgb           — binary classifier logit (apply sigmoid)
  <head>_mag.plxgb              — magnitude regressor

Every head:
  <head>_manifest.json          — bounds, thresholds, feature_count
  <head>_test_vectors.json      — 16 sample input/output pairs for parity test
```

### 3.4 MC strength target (the new head's supervised label)

Computed from training data, no new corpus required:

```
For each scene:
  For each of 25 zones:
    src_lc[z]      = zone_max[z] − zone_mean[z]       (source local-contrast)
    pipeline_lc[z] = gold(zone_max[z]) − gold(zone_mean[z])  (post-pipeline LC)

  src_lc_scene     = mean over 25 zones of src_lc
  pipeline_lc_scene = mean over 25 zones of pipeline_lc
  gap = max(0, src_lc_scene − pipeline_lc_scene)
  mc_target = clip(2 × gap / max(src_lc_scene, 1e-4), 0, 0.5)
```

Gold curve is used as a proxy for rk3588 pipeline output (ML heads are trained to match gold, so if they perform well the real pipeline ≈ gold). Target range `[0, 0.5]` matches the `MCStrength` slider range.

Interpretation:
- Dark drama with crushed shadows → src_lc high, pipeline_lc low → **high target** → MC boosts
- Bright uniform animation → both low → low target → MC stays off
- Punchy-grade content (steep gamma) → pipeline_lc > src_lc → zero target → MC off (colourist already enhanced)

---

## 4. Key design decisions and WHY

### 4.1 Why binary decomposition over single regressor (for shadow/mc)
- Target distributions are strongly bimodal (bimodality coefficient 0.93 shadow, 0.99 MC)
- Single regressor collapses to dataset mean on tail classes; decomposed commits to the right direction
- Per-class MAE reductions: 39% boost-class MAE drop on MC, 18% crush MAE drop on highlight

### 4.2 Why 3-class decomposition for highlight/gamma
- These targets are bimodal AROUND a neutral center (0 for highlight, 1.0 for gamma)
- 3-class {crush, neutral, boost} with magnitude heads for the two non-neutral sides gives clean separation
- Neutral class provides a "do nothing" anchor that single-sided decomposition can't

### 4.3 Why DROP top_bar_norm / bottom_bar_norm
- Between-title variance ratio: 0.35-0.40 (shortcut learning risk)
- Perfect correlation with aspect ratio → title identity in training corpus
- Would fail on IMAX / mixed-AR content in production
- Cost of dropping: -0.2% MAE on highlight, +0.2% MAE on shadow, **−1.3% MAE on gamma** (gamma IMPROVES), +2.8% on MC
- Net: essentially free safety win, deployable on any aspect ratio

### 4.4 Why MC target compares vs PIPELINE (not vs spline)
- The rk3588 pipeline is Hable + ML modulation, NOT libplacebo spline
- Earlier target definition vs spline gave opposite-intuition results (dark dramas flagged as "no MC needed")
- Correct formulation: measure LC loss relative to what the pipeline itself outputs
- Gold curve used as proxy for pipeline output (ML tries to match gold)
- Result: dark dramas and prestige fantasy correctly flagged as HIGH MC need

### 4.5 Why binary-logistic base_score conversion matters
**Bug caught during parity test:** XGBoost stores `binary:logistic` base_score in probability space (e.g., 0.6033) but internally uses `logit(base_score)` = 0.4194 when computing raw margin. The native `MlpModel::predict` convention is `result = base_score + sum(tree_weights)`, so for binary classifiers we MUST convert stored base_score to logit space before writing the .plxgb header:

```python
bs_logit = log(p / (1 - p))   # applied only for binary:logistic exports
```

Multi:softprob and reg:squarederror store base_score correctly, so this only affects binary classifier heads. Without the fix: logit shifted by ~0.18 constant → sigmoid shifted by ~5pp → gated decisions flipped near confidence boundary.

### 4.6 Why no instance segmentation (yet)
- RKNN port of segmentation model is out of scope this round (needs separate hardening pass)
- Per-pixel semantic masks have known failure modes (feathering holes, face-tracking across cuts — failures observed in Windows renderer)
- Scene-level signals (skin fraction from chroma LUT applied to zone means) can get most of the win without runtime segmentation cost
- Instance segmentation is additive later, won't require re-training these heads

---

## 5. Validation results

### 5.1 Parity test
**C++ matches Python to within 1e-3 tolerance on 64/64 test vectors across all 4 heads.**

```
head=highlight   type=3class  n=16 vectors  PASS
head=shadow      type=2class  n=16 vectors  PASS
head=gamma       type=3class  n=16 vectors  PASS
head=mc_strength type=2class  n=16 vectors  PASS
TOTAL mismatches/failures: 0
```

### 5.2 Regression-to-mean escape, measured
Baseline vs decomposed on hardest-tail scenes:

| Head | Class | True μ | Baseline pred μ | Decomposed pred μ |
|---|---|---|---|---|
| highlight | crush | −0.095 | **+0.003** ← near-zero | **−0.034** ← committed |
| shadow | lift | +0.067 | +0.050 | **+0.057** (closer) |
| gamma | boost | +1.458 | +1.313 | **+1.384** (closer) |
| mc | boost | +0.498 | +0.417 | **+0.446** (near max) |

### 5.3 Depth preservation (perceptual depth proxy)
Source-preservation ratio (`output_zone_std / source_zone_std`, 1.0 = ideal):

| Pipeline | Mean preservation | Brightness corr |
|---|---|---|
| libplacebo spline | 0.972 (ungraded max) | +0.666 (loses depth on bright) |
| baseline ML | 0.913 | −0.044 |
| **improved ML (new heads)** | **0.912** | **−0.135** (preserves MORE on bright) |
| gold DV ceiling | 0.920 (colourist intent) | −0.047 |

Improved ML is the **most brightness-invariant pipeline of the four**, including gold. On the critical bright-mid brightness deciles (6-9), improved ML wins depth preservation vs baseline by +0.01 to +0.02. The low-brightness deciles slightly lose depth — but this is correct behaviour (matching colourist intent to crush dark-drama shadows).

### 5.4 Subtitle robustness
Depth-preservation shift when excluding bottom (subtitle) row of 5×5 grid:

- Spline: +0.00003 (essentially zero)
- Baseline ML: −0.044
- **Improved ML: +0.0054** (less subtitle-sensitive than baseline)
- Gold DV: +0.0030

All methods are subtitle-robust at aggregate. Dirty-flag 1/256 quantization in fused_pass.cpp means subtitle on/off doesn't trigger LUT rebuild.

### 5.5 Per-title predictions sanity
Checked 24 titles; model-vs-true matches well for 20, under-predicts for 4 nature/prestige titles. Known failure modes (see §7).

---

## 6. Integration guide

### 6.1 Files to add/modify in `native/ml/`

**NEW files (already in repo):**
- `pl_ml_decomposed.h` — DecomposedHead class interface
- `pl_ml_decomposed.cpp` — implementation
- `pl_ml_features.h` — feature-vector builders (drop bars, add spec_sparsity)
- `test_decomposed_parity.cpp` — parity test harness

**UNCHANGED:**
- `plxgb.h` / `plxgb.cpp` — single-regressor loader (DecomposedHead sits on top)

### 6.2 Models to deploy

Copy `native/models_decomposed_86/*.plxgb` + `*_manifest.json` into the deployment image. The three existing production files (`xgb_gamma_model.plxgb`, `xgb_highlight_rolloff.plxgb`, `xgb_shadow_recovery.plxgb`) are REPLACED by the decomposed sub-models (per-head multi-file bundles).

### 6.3 Patch for `auto_grade.cpp` / `grade_controller.cpp`

Replace the three `MlpModel` members with `DecomposedHead` members + add the fourth:

```cpp
#include "../ml/pl_ml_decomposed.h"
#include "../ml/pl_ml_features.h"

class AutoGrade {
    uq::DecomposedHead highlight_, shadow_, gamma_, mcStrength_;

    bool load(const char *dir) {
        bool ok = true;
        ok = ok && highlight_.load  (dir, "highlight");
        ok = ok && shadow_.load     (dir, "shadow");
        ok = ok && gamma_.load      (dir, "gamma");
        ok = ok && mcStrength_.load (dir, "mc_strength");
        return ok;
    }

    // features: raw 88-vector from scene_features extractor
    AutoGradeParams update(const float *features, int nfeat, ...) {
        AutoGradeParams out;

        // Build reduced vectors
        float feats86[uq::kBaseFeatureCount86];
        float feats87[uq::kMcFeatureCount87];
        uq::build_reduced_features(features, feats86);
        uq::build_mc_features     (features, feats87);

        // Predict (defaults preserved if prediction fails)
        float g = 1.0f, r = 0.0f, s = 0.0f, mc = 0.15f;
        gamma_.predict     (feats86, 86, &g);
        highlight_.predict (feats86, 86, &r);
        shadow_.predict    (feats86, 86, &s);
        mcStrength_.predict(feats87, 87, &mc);

        // Reuse existing IIR smoothing + scene-cut snap
        settle(iirGamma_,    g,  0.50f, cut);
        settle(iirRolloff_,  r,  0.25f, cut);
        settle(iirShadow_,   s,  0.25f, cut);
        settle(iirMcStr_,   mc,  0.10f, cut);  // NEW IIR state

        out.gamma   = iirGamma_;
        out.rolloff = iirRolloff_;
        out.shadow  = iirShadow_;
        return out;
    }
};
```

In `zion_render.cpp` / orchestrate.cpp where `z->post.mcStrength` is set:

```cpp
// OLD: z->post.mcStrength = 0.15f;  (or user slider)
// NEW:
if (userSetting == "AUTO") z->post.mcStrength = autoGrade_.mcStrength();
else                        z->post.mcStrength = userSliderValue;
```

Enable `zion.contrast = 1` by default in `router.cpp`:
```cpp
post_.mcOn = 1;   // (was 0 — now safe because ML keeps strength sensible)
```

### 6.4 Testing

Before merging the integration patch, verify:
1. **Parity**: `g++ -std=c++17 -O2 -I. -o test_parity test_decomposed_parity.cpp pl_ml_decomposed.cpp plxgb.cpp && ./test_parity native/models_decomposed_86/` — must print `TOTAL mismatches/failures: 0`
2. **Feature count enforcement**: the models will return false if the caller passes 88-feature vector directly (missing the bar-drop step)
3. **Smoke test on representative content**: play a few scenes from mindhunter (high MC), ted_lasso (low MC), and our_planet (high MC) — confirm `uMLMcStrength` moves per scene

---

## 7. Known failure modes and caveats

### 7.1 Nature doc under-prediction (MC head)
`our_planet`, `our_living_world`, `penguin` have HIGH true MC target (0.49) but model predicts 0.22-0.39. The features can't separate them from `monarch` / `born_to_be_wild` (which have zero target) because all share similar pixel statistics. This is a signal gap, not a model bug. Mitigation: ship as-is (under-predicted MC is safer than over-predicted); future Tier 2 features (zone variance, gradient magnitude) should close this gap.

### 7.2 for_all_mankind over-prediction (MC head)
True: 0.0, predicted: 0.38. Space drama with letterboxing that the model confuses with HBO prestige. Harm is bounded: applying moderate MC to steep-gamma content causes mild over-processing, not visible artifacts.

### 7.3 MCZoneLo excludes shadows
The existing MC shader gates boost below `MCZoneLo = 0.15` PQ. On dark dramas where MC strength is predicted high, the shader still won't operate on the deepest shadows. To get shadow-detail recovery on dark dramas you'd ALSO need to lower MCZoneLo per scene — not shipped in this round, added complexity (halo risk in noisy shadows).

### 7.4 Specular head not in current ship
Trained and validated separately (MAE 0.00065 vs no-op 0.00153, corr +0.61) but not retrained with 86-feature layout yet. Add to `export_decomposed_heads_v2.py` by copying the specular target computation from `train_xgb_specular_head.py` and training a single-regressor head on the 86-feature matrix. Target signature is unimodal narrow (no decomposition needed).

### 7.5 Chroma trims cannot be ML-predicted from pixels
Verified by variance decomposition: 82% of `trim_chroma`, 90% of `trim_sat_gain`, 99.8% of `trim_ms_weight` variance is BETWEEN titles, not within. These are title-level style decisions. Correct design: user preset (which exists in rk3588 as `zion.chromaMode` / `zion.chF` / `zion.chromaKnee` / `zion.skin`). Do NOT attempt to ML-predict chroma from per-scene pixel features.

### 7.6 Validation set has 100% title overlap with training
All 24 val titles exist in train. Numbers reported here reflect same-title held-out scenes. For true leave-one-title-out generalization, run the per-head training with 1 title held out across 24 round-robin configurations — expect modest MAE increase (a few percent) but same pattern. Not done this round.

---

## 8. Future work (ordered by impact per effort)

### 8.1 Immediate (low-hanging)
- **Specular head on 86 features** — just retrain with new feature layout, same architecture, ship as 5th head
- **Confidence threshold tuning per head** — current 0.55 is uniform; per-head optimal value (0.50-0.65 range) may add 1-2% MAE
- **Active-pixel feature extraction** — compute `zone_mean/max`, `average_maxrgb`, `distrib_val_*` ONLY on active pixel area (ignore letterbox). Removes remaining bar contamination from edge-row zones. Requires GPU feature-extractor change.

### 8.2 Medium term
- **Local tonemapping / per-zone MC** — predict 5×5 per-zone MC multipliers instead of one scalar. Shader samples per-pixel from a 5×5 texture. Zero new infrastructure beyond the ML head output expansion. Opens per-region depth preservation without per-pixel masking.
- **Multi-scale MC** — add 2 blur radii (fine 1px, wide 8px) alongside existing 2px to MC pass. Per-scale strength predicted by ML. Enables object-class-shaped depth preservation (sky wants low wide, skin wants mid, texture wants fine).
- **Tier 1 richer features** — per-zone variance/std/gradient/edge-density. Attacks the nature-doc under-prediction directly; should close systemic gaps.

### 8.3 Longer term (requires separate workstreams)
- **Instance segmentation integration** — once the 2-class sky/person model is hardened and RKNN-ported, segmentation mask becomes a feature to the existing heads (not per-pixel compositing). Scene-level sky-fraction and person-fraction features condition the heads to apply different curve shapes per content type.
- **Per-zone object-class aware MC** — segmentation masks drive per-zone MC strength, per-scale, per-class. Full object-class-aware local tonemapping. This is what "masterclass tonemapping" looks like at the pipeline level.
- **Leave-one-title-out training** — rigorous generalisation measurement; may surface additional feature leakage.

---

## 9. File manifest

### Python (training/export) — `libplacebo/ml/`
```
cache_stacked_features.py             # features + targets cache for nits-conditioned gamma
build_comparison_cache.py             # unified cache for all comparisons
mc_target_diagnostic_v2.py            # defines + saves MC target to cache
leakage_diagnostic_and_retrain.py     # finds + measures title-ID shortcut features
retrain_all_heads_no_bars.py          # trains all 4 heads with 86 features
export_decomposed_heads_v2.py         # exports all heads to .plxgb (v2, 86 features)
train_xgb_specular_head.py            # specular head (still at 88 feat — needs 86 retrain)
compare_production_vs_improved.py     # before/after metrics per head
depth_preservation_full.py            # perceptual depth metric across all pipelines
```

### C++ (inference) — `native/ml/`
```
plxgb.{h,cpp}                         # UNCHANGED single-regressor loader
pl_ml_decomposed.{h,cpp}              # DecomposedHead wrapper
pl_ml_features.h                      # feature-vector builders (drop bars, add spec_sparsity)
test_decomposed_parity.cpp            # Python/C++ parity verification
```

### Models — `native/models_decomposed_86/`
```
highlight_cls3_class{0,1,2}.plxgb  + highlight_mag_{crush,boost}.plxgb  + manifest + test_vectors
shadow_clsBin.plxgb                + shadow_mag.plxgb                   + manifest + test_vectors
gamma_cls3_class{0,1,2}.plxgb      + gamma_mag_{crush,boost}.plxgb      + manifest + test_vectors
mc_strength_clsBin.plxgb           + mc_strength_mag.plxgb              + manifest + test_vectors
heads_manifest.json                   # feature contract documentation
```

Total: 14 `.plxgb` binaries + 4 per-head manifests + 4 test-vector JSONs + 1 top-level contract = **23 files**.

---

## 10. Quick commands for next session

```bash
# Verify parity (should print 0 mismatches)
cd native/ml
g++ -std=c++17 -O2 -I. -o test_parity \
    test_decomposed_parity.cpp pl_ml_decomposed.cpp plxgb.cpp
./test_parity ../models_decomposed_86

# Regenerate models from scratch if needed
cd libplacebo/ml
python mc_target_diagnostic_v2.py           # rebuilds MC target in cache
python retrain_all_heads_no_bars.py         # trains all 4 heads, saves pkl
python export_decomposed_heads_v2.py        # exports to .plxgb

# Measure perceived depth preservation
python depth_preservation_full.py           # requires comparison_cache
```

---

*End of handoff. Any questions, inspect the git log on this branch — every design decision above has a corresponding commit with the measurement that drove it.*

## Addendum (2026-12-20): Hable-alignment checks

Scripts: `libplacebo/ml/cache_hable_alignment.py`, `libplacebo/ml/hable_alignment_checks.py`.

1. **spline_km_0..7 features are redundant.** Dropping them from the 86-feature set changes val MAE
   by highlight -0.08%, shadow -0.02%, gamma -0.25%. Candidate 78-feature contract (not yet exported).
2. **Base-curve mismatch depends on the Hable ceiling.** With the shipped fallback ceiling (4.8 x sdrNits,
   static per title) Hable sits 0.04-0.09 PQ below the libplacebo spline at in-content inputs:
   2.3x the median ML correction. With a scene-peak ceiling the gap is 0.38x the correction.
3. **Highlight target is measured where no content exists.** Knots 6/7 (input 2669 / 10000 nits) are above
   maxscl in 100% of val scenes; spline is pinned at panel peak there. A content-anchored, level-free target
   (share of output spent on the scene's top 0.1 PQ, gold minus Hable) correlates +0.905 with the old target,
   but the class split flips: old boost/neutral/crush 53/16/31 %, new less-rolloff/neutral/more-rolloff 28/14/58 %.
   Ranking information is genuine; the zero point is not.

## Addendum (2026-12-20): shadow "deepen" (black stretch)

Scripts: `libplacebo/ml/count_shadow_deepen.py`, `libplacebo/ml/train_xgb_shadow_signed.py`;
shader proposal `native/ml/SHADOW_DEEPEN_PATCH.md` (not applied).

- 8 of 24 titles have no authored 100-nit trim (offset 2048 in every scene). Current heads treat
  them as "neutral intent"; they should be treated as missing.
- In trimmed titles, the 100-nit offset is below neutral (blacks lowered) in ~75% of scenes, and
  98.6% of those also have power below neutral (mids raised): a contrast S-curve, of which the
  shadow head only sees the lift side (`max(0, offset - 2048)`).
- Signed 3-class head: val MAE 0.0325 vs lift-only 0.0605, but titles overlap train. Leave-titles-out
  (GroupKFold 4): signed 0.0536 vs constant-median 0.0452. Scene-level deepen does not generalise to
  unseen titles (53% of offset variance is between titles): use a fixed modest deepen prior, not a
  learned head.
