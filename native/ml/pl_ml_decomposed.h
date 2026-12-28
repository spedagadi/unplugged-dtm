// pl_ml_decomposed.h — Decomposed-head inference wrapper for the Zion models.
//
// Sits on top of the existing MlpModel (native/ml/plxgb.*) without modifying
// it. Each decomposed head loads several .plxgb files (one per classifier
// class + magnitude regressors) and exposes a single predict() call that
// implements the gated classifier+magnitude composition you trained in Python.
//
// File-naming convention (matches export_decomposed_heads.py):
//   3-class head (highlight, gamma):
//     <head>_cls3_class0.plxgb      — classifier raw logit for class 0 (crush)
//     <head>_cls3_class1.plxgb      — classifier raw logit for class 1 (neutral)
//     <head>_cls3_class2.plxgb      — classifier raw logit for class 2 (boost)
//     <head>_mag_crush.plxgb        — crush-magnitude regressor
//     <head>_mag_boost.plxgb        — boost-magnitude regressor
//     <head>_manifest.json          — thresholds and bounds
//
//   2-class head (shadow):
//     <head>_clsBin.plxgb           — binary classifier logit (apply sigmoid)
//     <head>_mag.plxgb              — lift-magnitude regressor
//     <head>_manifest.json
//
//   Single regressor head (specular):
//     <head>.plxgb                  — direct regressor, output passed through
//     <head>_manifest.json
//
// Example usage inside AutoGrade::update():
//   float out = 0.0f;
//   if (highlightHead.predict(features, nfeat, &out)) {
//       // out is the gated signed delta in [-0.30, +0.50]
//   }
#pragma once

#include <cstdint>
#include <cstring>
#include <string>

#include "plxgb.h"  // existing single-regressor loader

namespace uq {

enum class HeadType {
    SingleRegressor = 0,  // specular
    BinaryDecomposed = 1, // shadow
    TernaryDecomposed = 2 // highlight, gamma
};

struct DecomposedHeadSpec {
    HeadType type = HeadType::SingleRegressor;

    // Common: target bounds (clip the final output)
    float center = 0.0f;      // neutral value (0.0 for highlight, 1.0 for gamma)
    float lo = 0.0f;          // delta min (relative to center)
    float hi = 0.0f;          // delta max (relative to center)

    // 3-class
    float max_crush_mag = 0.0f;  // clip for crush magnitude regressor output
    float max_boost_mag = 0.0f;  // clip for boost magnitude regressor output
    float conf_threshold = 0.55f; // gated-mode hard confidence

    // 2-class
    float max_mag = 0.0f;         // clip for lift magnitude regressor
    float conf_lo = 0.40f;        // gated-mode confidence band lo
    float conf_hi = 0.60f;        // gated-mode confidence band hi
};

class DecomposedHead {
public:
    DecomposedHead() = default;

    // Loads all .plxgb files for one head from model_dir.
    // head_name: "highlight", "shadow", "gamma", "specular"
    // Returns false if any required file fails to load.
    bool load(const char *model_dir, const char *head_name);

    bool ready() const { return loaded_; }

    // Predicts the gated final output for this head.
    // features: feature vector (length must match model's expected count)
    // nfeat: number of features provided
    // out: predicted value (signed delta applied to center, then clipped to bounds)
    // Returns false if models not loaded or feature count mismatches.
    bool predict(const float *features, int nfeat, float *out) const;

    // Lower-level accessors for debug / telemetry (which class won, probs, etc.)
    struct TernaryDetail {
        float proba[3];        // softmax probabilities [crush, neutral, boost]
        int   argmax;          // 0=crush, 1=neutral, 2=boost
        float mag_crush;       // clipped crush magnitude
        float mag_boost;       // clipped boost magnitude
        float hard_delta;      // delta from hard argmax prediction
        float soft_delta;      // delta from expected value
        float gated_delta;     // the one that gets applied
    };
    bool predictTernaryDetail(const float *features, int nfeat, TernaryDetail *d) const;

    struct BinaryDetail {
        float p_action;        // P(action=lift) after sigmoid
        float mag;             // clipped magnitude
        float hard_out;        // output if hard-argmax
        float soft_out;        // output if soft (expected value)
        float gated_out;       // the one that gets applied
    };
    bool predictBinaryDetail(const float *features, int nfeat, BinaryDetail *d) const;

    const DecomposedHeadSpec &spec() const { return spec_; }

private:
    bool loaded_ = false;
    DecomposedHeadSpec spec_;

    // For 3-class: 3 classifier models (one per class) + 2 magnitude regressors
    MlpModel cls_[3];
    MlpModel mag_crush_;
    MlpModel mag_boost_;

    // For 2-class: 1 classifier (logit, sigmoid-activated) + 1 magnitude regressor
    MlpModel cls_bin_;
    MlpModel mag_;

    // For single regressor: 1 model
    MlpModel single_;

    // Reads <model_dir>/<head>_manifest.json (minimal parser, extracts the
    // specific fields this wrapper needs — no third-party JSON dependency).
    bool loadSpecFromManifest(const char *model_dir, const char *head_name);
};

}  // namespace uq
