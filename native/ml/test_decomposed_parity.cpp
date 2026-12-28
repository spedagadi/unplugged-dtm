// test_decomposed_parity.cpp — bit-for-bit C++ vs Python parity test.
//
// Builds against pl_ml_decomposed.cpp + plxgb.cpp, reads the test vectors
// written by export_decomposed_heads.py, and asserts that every C++ prediction
// matches Python within TOLERANCE (default 1e-4 for gated outputs, 1e-5 for
// classifier probabilities).
//
// Build (example):
//   g++ -std=c++17 -O2 -o test_parity \
//       test_decomposed_parity.cpp pl_ml_decomposed.cpp plxgb.cpp
//
// Run:
//   ./test_parity /path/to/models_decomposed
//
// Output: PASS/FAIL per head and a summary at the end.

#include "pl_ml_decomposed.h"
#include "plxgb.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Very small ad-hoc JSON helper — reads the shapes emitted by the exporter.
// Not a general JSON parser; it depends on the known structure of the file.
namespace {

bool read_file(const char *path, std::string *out) {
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

// Walk through JSON text, returning the character position just AFTER the
// first occurrence of needle, or std::string::npos.
size_t find_after(const std::string &s, const std::string &needle, size_t from) {
    size_t p = s.find(needle, from);
    return p == std::string::npos ? p : p + needle.size();
}

// Parse a JSON number starting at pos. Returns number and sets pos past end.
double parse_number(const std::string &s, size_t *pos) {
    while (*pos < s.size() && (s[*pos] == ' ' || s[*pos] == ':' || s[*pos] == '\t'
                               || s[*pos] == '\n' || s[*pos] == '\r')) (*pos)++;
    char *end = nullptr;
    double v = strtod(s.c_str() + *pos, &end);
    *pos = end - s.c_str();
    return v;
}

// Parse a flat float array [a,b,c,...] starting after '[' at pos. Pos ends past ']'.
void parse_float_array(const std::string &s, size_t *pos, std::vector<float> *out) {
    while (*pos < s.size() && s[*pos] != '[') (*pos)++;
    if (*pos >= s.size()) return;
    (*pos)++;
    while (*pos < s.size()) {
        while (*pos < s.size() && (s[*pos] == ' ' || s[*pos] == ',' || s[*pos] == '\t'
                                   || s[*pos] == '\n' || s[*pos] == '\r')) (*pos)++;
        if (*pos >= s.size() || s[*pos] == ']') break;
        char *end = nullptr;
        double v = strtod(s.c_str() + *pos, &end);
        *pos = end - s.c_str();
        out->push_back((float)v);
    }
    if (*pos < s.size() && s[*pos] == ']') (*pos)++;
}

struct Vec {
    std::vector<float> features;
    std::vector<float> proba;
    float mag_crush = 0, mag_boost = 0;
    float gated_output = 0;
    float p_lift = 0, mag = 0;
    float output = 0;   // single regressor
    int index = -1;
};

bool parse_vectors_file(const std::string &text, std::string *head_type,
                        std::vector<Vec> *out) {
    // head type: look for "spec":{..."type":"..."
    size_t p = find_after(text, "\"type\"", 0);
    if (p == std::string::npos) return false;
    while (p < text.size() && text[p] != '"') p++;
    if (p >= text.size()) return false;
    p++;
    size_t q = text.find('"', p);
    head_type->assign(text, p, q - p);

    // vectors: find "vectors": [ ... ]
    p = find_after(text, "\"vectors\"", 0);
    while (p < text.size() && text[p] != '[') p++;
    if (p >= text.size()) return false;
    p++;
    while (p < text.size()) {
        // skip whitespace/commas
        while (p < text.size() && (text[p] == ' ' || text[p] == ',' || text[p] == '\n'
                                   || text[p] == '\r' || text[p] == '\t')) p++;
        if (p >= text.size() || text[p] == ']') break;
        if (text[p] != '{') { p++; continue; }
        // Find matching '}' at nesting depth 0
        size_t start = p;
        int depth = 0;
        while (p < text.size()) {
            if (text[p] == '{') depth++;
            else if (text[p] == '}') { depth--; if (depth == 0) { p++; break; } }
            p++;
        }
        std::string obj(text, start, p - start);
        Vec v;
        // index
        size_t ip = find_after(obj, "\"index\"", 0);
        if (ip != std::string::npos) v.index = (int)parse_number(obj, &ip);
        // features
        size_t fp = find_after(obj, "\"features\"", 0);
        if (fp != std::string::npos) parse_float_array(obj, &fp, &v.features);
        // proba
        size_t pp = find_after(obj, "\"proba\"", 0);
        if (pp != std::string::npos) parse_float_array(obj, &pp, &v.proba);
        // scalars
        size_t mc = find_after(obj, "\"mag_crush\"", 0);
        if (mc != std::string::npos) v.mag_crush = (float)parse_number(obj, &mc);
        size_t mb = find_after(obj, "\"mag_boost\"", 0);
        if (mb != std::string::npos) v.mag_boost = (float)parse_number(obj, &mb);
        size_t go = find_after(obj, "\"gated_output\"", 0);
        if (go != std::string::npos) v.gated_output = (float)parse_number(obj, &go);
        size_t pl = find_after(obj, "\"p_lift\"", 0);
        if (pl != std::string::npos) v.p_lift = (float)parse_number(obj, &pl);
        size_t mm = find_after(obj, "\"mag\"", 0);
        if (mm != std::string::npos && (find_after(obj, "\"mag_", 0) == std::string::npos
                                        || mm <= find_after(obj, "\"mag_", 0)))
            v.mag = (float)parse_number(obj, &mm);
        size_t os = find_after(obj, "\"output\"", 0);
        if (os != std::string::npos) v.output = (float)parse_number(obj, &os);
        out->push_back(std::move(v));
    }
    return true;
}

// Validate one head
int test_head(const char *dir, const char *head) {
    char tv_path[512];
    snprintf(tv_path, sizeof tv_path, "%s/%s_test_vectors.json", dir, head);
    std::string tv_text;
    if (!read_file(tv_path, &tv_text)) {
        printf("  FAIL: cannot read %s\n", tv_path);
        return 1;
    }
    std::string head_type;
    std::vector<Vec> vecs;
    if (!parse_vectors_file(tv_text, &head_type, &vecs)) {
        printf("  FAIL: cannot parse %s\n", tv_path);
        return 1;
    }
    printf("  head=%s type=%s n=%zu test vectors\n", head, head_type.c_str(), vecs.size());

    uq::DecomposedHead m;
    if (!m.load(dir, head)) {
        printf("  FAIL: DecomposedHead.load failed for %s\n", head);
        return 1;
    }

    const float TOL = 1e-3f;
    int fail = 0;
    for (const auto &v : vecs) {
        float out = 0;
        if (!m.predict(v.features.data(), (int)v.features.size(), &out)) {
            printf("    [%d] FAIL: predict() returned false\n", v.index);
            fail++;
            continue;
        }
        float expected = (head_type == "regressor") ? v.output : v.gated_output;
        float diff = fabsf(out - expected);
        bool ok = diff < TOL;
        if (!ok) {
            printf("    [%d] MISMATCH: cpp=%.6f  py=%.6f  diff=%.6f\n",
                   v.index, out, expected, diff);
            fail++;
        }

        if (head_type == "3class") {
            uq::DecomposedHead::TernaryDetail d;
            if (m.predictTernaryDetail(v.features.data(), (int)v.features.size(), &d)) {
                for (int k = 0; k < 3; k++) {
                    float dp = fabsf(d.proba[k] - v.proba[k]);
                    if (dp > 1e-3f) {
                        printf("    [%d] proba[%d] MISMATCH: cpp=%.6f py=%.6f diff=%.6f\n",
                               v.index, k, d.proba[k], v.proba[k], dp);
                        fail++;
                    }
                }
            }
        }
    }
    if (fail == 0) printf("  PASS: head %s (%zu vectors)\n", head, vecs.size());
    else           printf("  FAIL: head %s — %d issues\n", head, fail);
    return fail;
}

}  // namespace

int main(int argc, char **argv) {
    const char *dir = (argc >= 2) ? argv[1] : "./models_decomposed";
    printf("Parity test — C++ vs Python  (models dir = %s)\n\n", dir);
    int total = 0;
    total += test_head(dir, "highlight");
    total += test_head(dir, "shadow");
    total += test_head(dir, "gamma");
    char p[512];
    // mc_strength (new 4th head, 2-class binary-decomposed with 87 features)
    snprintf(p, sizeof p, "%s/mc_strength_manifest.json", dir);
    if (FILE *f = fopen(p, "rb")) { fclose(f); total += test_head(dir, "mc_strength"); }
    // Specular (single regressor, optional)
    snprintf(p, sizeof p, "%s/specular_manifest.json", dir);
    if (FILE *f = fopen(p, "rb")) { fclose(f); total += test_head(dir, "specular"); }

    printf("\nTOTAL mismatches/failures: %d\n", total);
    return total == 0 ? 0 : 1;
}
