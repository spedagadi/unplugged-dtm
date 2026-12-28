// pl_ml_features.h — Feature-vector builders for the decomposed ML heads.
//
// The models shipped in native/models_decomposed_86/ expect a 86-feature base
// vector (OR 87 for the mc_strength head). The raw feature-extractor emits
// 88 features; this header provides the thin adapter that:
//   - DROPS the two bar features (top_bar_norm, bottom_bar_norm)
//   - OPTIONALLY APPENDS the engineered spec_sparsity feature for mc_strength
//
// Why: the bar features are title-identity shortcuts (each training title has
// a consistent aspect ratio), which generalises poorly to IMAX / variable-AR
// content. Dropping them costs <0.5% MAE on highlight/shadow/gamma and 2.8%
// on mc_strength, but gives aspect-ratio-invariant behaviour on real-world
// content. The feature_count in each head's .plxgb header ENFORCES the right
// vector shape — MlpModel::predict returns false if the caller passes the
// wrong count.
#pragma once

#include <cstddef>
#include <cstdint>

namespace uq {

// Base feature count after dropping bar features
constexpr int kBaseFeatureCount86 = 86;
// MC head takes 86 + spec_sparsity
constexpr int kMcFeatureCount87 = 87;
// Raw extractor still emits 88 (for backwards-compat / debug visibility)
constexpr int kRawFeatureCount88 = 88;

// Indices of the two bar features in the RAW 88-vector
constexpr int kTopBarNormIdx = 85;
constexpr int kBottomBarNormIdx = 86;

// Feature indices in the REDUCED 86-vector that the engineered spec_sparsity
// formula needs. (Position of maxscl and fraction_bright_pixels is below the
// dropped bar indices, so they are unchanged.)
constexpr int kMaxsclIdx = 0;
constexpr int kFractionBrightPixelsIdx = 2;

// Position of the appended spec_sparsity feature in the MC head's 87-vector.
constexpr int kSpecSparsityIdxInMcVec = 86;

// Copy 86 features from raw88[] into reduced86[], omitting indices 85 and 86
// (top/bottom bar). Caller provides storage for 86 floats.
inline void build_reduced_features(const float *raw88, float *reduced86) {
    // Indices 0-84 copy as-is (85 floats)
    for (int i = 0; i < 85; i++) reduced86[i] = raw88[i];
    // Skip raw index 85 (top_bar_norm) and 86 (bottom_bar_norm)
    // Raw index 87 → reduced index 85
    reduced86[85] = raw88[87];
}

// Build the 87-feature vector the mc_strength head expects:
//   - first 86 features: reduced base (from build_reduced_features)
//   - index 86: spec_sparsity = maxscl × (1 − fraction_bright_pixels)
inline void build_mc_features(const float *raw88, float *mc87) {
    build_reduced_features(raw88, mc87);
    float maxscl  = mc87[kMaxsclIdx];
    float frac_br = mc87[kFractionBrightPixelsIdx];
    if (frac_br < 0.0f) frac_br = 0.0f;
    if (frac_br > 1.0f) frac_br = 1.0f;
    mc87[kSpecSparsityIdxInMcVec] = maxscl * (1.0f - frac_br);
}

}  // namespace uq
