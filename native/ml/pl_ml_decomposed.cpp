// pl_ml_decomposed.cpp — see header for architecture and conventions.
#include "pl_ml_decomposed.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace uq {
namespace {

// Minimal numeric-field JSON reader — enough for the fields the wrapper reads
// from the manifest. Looks for the pattern `"key"\s*:\s*<number>` anywhere in
// the file. Returns true if found; false leaves *out untouched.
bool parseNumberField(const char *json_text, const char *key, double *out) {
    std::string pat = std::string("\"") + key + "\"";
    const char *p = strstr(json_text, pat.c_str());
    if (!p) return false;
    p += pat.size();
    // Skip whitespace and the ':'
    while (*p == ' ' || *p == ':' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    char *end = nullptr;
    double v = strtod(p, &end);
    if (end == p) return false;
    *out = v;
    return true;
}

bool parseStringField(const char *json_text, const char *key,
                      std::string *out) {
    std::string pat = std::string("\"") + key + "\"";
    const char *p = strstr(json_text, pat.c_str());
    if (!p) return false;
    p += pat.size();
    while (*p == ' ' || *p == ':' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != '"') return false;
    p++;
    const char *end = strchr(p, '"');
    if (!end) return false;
    out->assign(p, end - p);
    return true;
}

bool readFile(const char *path, std::string *out) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    out->resize(n);
    size_t got = fread(out->data(), 1, (size_t)n, f);
    fclose(f);
    out->resize(got);
    return true;
}

float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

void softmax3(const float logits[3], float out[3]) {
    float m = std::max(std::max(logits[0], logits[1]), logits[2]);
    float e0 = expf(logits[0] - m);
    float e1 = expf(logits[1] - m);
    float e2 = expf(logits[2] - m);
    float s = e0 + e1 + e2;
    out[0] = e0 / s;
    out[1] = e1 / s;
    out[2] = e2 / s;
}

float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

}  // namespace

bool DecomposedHead::loadSpecFromManifest(const char *dir, const char *head) {
    char path[512];
    snprintf(path, sizeof path, "%s/%s_manifest.json", dir, head);
    std::string text;
    if (!readFile(path, &text)) {
        fprintf(stderr, "DecomposedHead: cannot read %s\n", path);
        return false;
    }
    std::string type_s;
    if (!parseStringField(text.c_str(), "type", &type_s)) return false;

    if (type_s == "3class") {
        spec_.type = HeadType::TernaryDecomposed;
        double v;
        if (parseNumberField(text.c_str(), "center",           &v)) spec_.center = (float)v;
        if (parseNumberField(text.c_str(), "lo",               &v)) spec_.lo = (float)v;
        if (parseNumberField(text.c_str(), "hi",               &v)) spec_.hi = (float)v;
        if (parseNumberField(text.c_str(), "max_crush_mag",    &v)) spec_.max_crush_mag = (float)v;
        if (parseNumberField(text.c_str(), "max_boost_mag",    &v)) spec_.max_boost_mag = (float)v;
        if (parseNumberField(text.c_str(), "conf_threshold",   &v)) spec_.conf_threshold = (float)v;
    } else if (type_s == "2class") {
        spec_.type = HeadType::BinaryDecomposed;
        double v;
        if (parseNumberField(text.c_str(), "hi",               &v)) spec_.hi = (float)v;
        if (parseNumberField(text.c_str(), "max_mag",          &v)) spec_.max_mag = (float)v;
        if (parseNumberField(text.c_str(), "conf_lo",          &v)) spec_.conf_lo = (float)v;
        if (parseNumberField(text.c_str(), "conf_hi",          &v)) spec_.conf_hi = (float)v;
    } else if (type_s == "regressor") {
        spec_.type = HeadType::SingleRegressor;
    } else {
        fprintf(stderr, "DecomposedHead: unknown head type '%s' in %s\n",
                type_s.c_str(), path);
        return false;
    }
    return true;
}

bool DecomposedHead::load(const char *dir, const char *head) {
    loaded_ = false;
    if (!loadSpecFromManifest(dir, head)) return false;

    char path[512];
    bool ok = true;
    if (spec_.type == HeadType::TernaryDecomposed) {
        for (int k = 0; k < 3; k++) {
            snprintf(path, sizeof path, "%s/%s_cls3_class%d.plxgb", dir, head, k);
            ok = ok && cls_[k].load(path);
        }
        snprintf(path, sizeof path, "%s/%s_mag_crush.plxgb", dir, head);
        ok = ok && mag_crush_.load(path);
        snprintf(path, sizeof path, "%s/%s_mag_boost.plxgb", dir, head);
        ok = ok && mag_boost_.load(path);
    } else if (spec_.type == HeadType::BinaryDecomposed) {
        snprintf(path, sizeof path, "%s/%s_clsBin.plxgb", dir, head);
        ok = ok && cls_bin_.load(path);
        snprintf(path, sizeof path, "%s/%s_mag.plxgb", dir, head);
        ok = ok && mag_.load(path);
    } else if (spec_.type == HeadType::SingleRegressor) {
        snprintf(path, sizeof path, "%s/%s.plxgb", dir, head);
        ok = ok && single_.load(path);
    }
    if (!ok) {
        fprintf(stderr, "DecomposedHead(%s): failed to load one or more models\n", head);
        return false;
    }
    loaded_ = true;
    return true;
}

bool DecomposedHead::predictTernaryDetail(const float *features, int nfeat,
                                          TernaryDetail *d) const {
    if (!loaded_ || spec_.type != HeadType::TernaryDecomposed) return false;
    float logits[3];
    for (int k = 0; k < 3; k++) {
        if (!cls_[k].predict(features, nfeat, &logits[k])) return false;
    }
    softmax3(logits, d->proba);
    d->argmax = (d->proba[0] >= d->proba[1] && d->proba[0] >= d->proba[2]) ? 0
              : (d->proba[2] >= d->proba[1] ? 2 : 1);

    float mc, mb;
    if (!mag_crush_.predict(features, nfeat, &mc)) return false;
    if (!mag_boost_.predict(features, nfeat, &mb)) return false;
    d->mag_crush = clampf(mc, 0.0f, spec_.max_crush_mag);
    d->mag_boost = clampf(mb, 0.0f, spec_.max_boost_mag);

    d->hard_delta = (d->argmax == 0) ? -d->mag_crush
                  : (d->argmax == 2) ?  d->mag_boost : 0.0f;
    d->soft_delta = d->proba[2] * d->mag_boost - d->proba[0] * d->mag_crush;

    float max_p = std::max(d->proba[0], std::max(d->proba[1], d->proba[2]));
    d->gated_delta = (max_p >= spec_.conf_threshold) ? d->hard_delta : d->soft_delta;
    return true;
}

bool DecomposedHead::predictBinaryDetail(const float *features, int nfeat,
                                         BinaryDetail *d) const {
    if (!loaded_ || spec_.type != HeadType::BinaryDecomposed) return false;
    float logit, mag;
    if (!cls_bin_.predict(features, nfeat, &logit)) return false;
    if (!mag_.predict(features, nfeat, &mag)) return false;
    d->p_action = sigmoid(logit);
    d->mag = clampf(mag, 0.0f, spec_.max_mag);
    d->hard_out = (d->p_action >= 0.5f) ? d->mag : 0.0f;
    d->soft_out = d->p_action * d->mag;
    bool confident = (d->p_action >= spec_.conf_hi) || (d->p_action <= spec_.conf_lo);
    d->gated_out = confident ? d->hard_out : d->soft_out;
    return true;
}

bool DecomposedHead::predict(const float *features, int nfeat, float *out) const {
    if (!loaded_ || !features || !out) return false;
    if (spec_.type == HeadType::TernaryDecomposed) {
        TernaryDetail d;
        if (!predictTernaryDetail(features, nfeat, &d)) return false;
        float v = spec_.center + d.gated_delta;
        *out = clampf(v, spec_.center + spec_.lo, spec_.center + spec_.hi);
        return true;
    }
    if (spec_.type == HeadType::BinaryDecomposed) {
        BinaryDetail d;
        if (!predictBinaryDetail(features, nfeat, &d)) return false;
        *out = clampf(d.gated_out, 0.0f, spec_.hi);
        return true;
    }
    if (spec_.type == HeadType::SingleRegressor) {
        float v;
        if (!single_.predict(features, nfeat, &v)) return false;
        *out = v;  // caller applies any additional clip/gain
        return true;
    }
    return false;
}

}  // namespace uq
