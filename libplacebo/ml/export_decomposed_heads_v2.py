"""
export_decomposed_heads_v2.py — exports 86-feature (no-bar) + MC head bundle
=============================================================================
Writes all 4 decomposed heads as .plxgb files in models_decomposed_86/:

  highlight_cls3_class{0,1,2}.plxgb + highlight_mag_{crush,boost}.plxgb
  shadow_clsBin.plxgb + shadow_mag.plxgb
  gamma_cls3_class{0,1,2}.plxgb + gamma_mag_{crush,boost}.plxgb
  mc_strength_clsBin.plxgb + mc_strength_mag.plxgb

Plus per-head manifest.json and test_vectors.json for parity verification.

Feature contract (declared in manifest):
  highlight, shadow, gamma: 86 features (88 base − 2 bar features)
  mc_strength             : 87 features (86 + spec_sparsity engineered)
"""
import argparse, json, os, struct, time, pickle
from pathlib import Path
import numpy as np, xgboost as xgb

CRUSH, NEU, BOOST = 0, 1, 2
MAGIC = b"PLXG"
VERSION = 1
BAR_IDX = [85, 86]   # top_bar_norm, bottom_bar_norm (REMOVED)


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def drop_bars(X):
    keep = np.setdiff1d(np.arange(X.shape[1]), BAR_IDX)
    return X[:, keep].astype(np.float32)

def add_spec_sparsity(X):
    """X is 86-feature; append spec_sparsity = maxscl × (1 − fraction_bright_pixels).
    In the 86-feature matrix, maxscl is still at index 0 and fraction_bright_pixels at index 2."""
    maxscl  = X[:, 0]
    frac_br = X[:, 2]
    spec    = (maxscl * (1.0 - np.clip(frac_br, 0, 1))).astype(np.float32).reshape(-1, 1)
    return np.hstack([X, spec]).astype(np.float32)


def mkreg(n, d=6, lr=0.05):
    return xgb.XGBRegressor(tree_method="hist", device="cpu",
        n_estimators=n, max_depth=d, learning_rate=lr,
        subsample=0.85, colsample_bytree=0.80,
        objective="reg:squarederror", random_state=42)

def mkclf(n, num_class, d=6, lr=0.05):
    if num_class == 2:
        return xgb.XGBClassifier(tree_method="hist", device="cpu",
            objective="binary:logistic",
            n_estimators=n, max_depth=d, learning_rate=lr,
            subsample=0.85, colsample_bytree=0.80,
            random_state=42, eval_metric="logloss")
    return xgb.XGBClassifier(tree_method="hist", device="cpu",
        objective="multi:softprob", num_class=num_class,
        n_estimators=n, max_depth=d, learning_rate=lr,
        subsample=0.85, colsample_bytree=0.80,
        random_state=42, eval_metric="mlogloss")


# ---------- plxgb writer ----------
def write_plxgb(booster_json, base_score, lr, out_path, trees_filter=None, feat_count=0):
    tree_model = booster_json["learner"]["gradient_booster"]["model"]
    all_trees = tree_model["trees"]
    trees = all_trees if trees_filter is None else [all_trees[i] for i in trees_filter]
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sIIIIff", MAGIC, VERSION, int(feat_count),
                            len(trees), 0, float(base_score), float(lr)))
        for tree in trees:
            left = tree["left_children"]; n = len(left)
            f.write(struct.pack("<I", n))
            for i in range(n):
                f.write(struct.pack("<iiifBB",
                    int(left[i]), int(tree["right_children"][i]),
                    int(tree["split_indices"][i]), float(tree["split_conditions"][i]),
                    int(tree["default_left"][i]), int(tree["split_type"][i])))
            f.write(struct.pack("<" + "f" * n, *(float(v) for v in tree["base_weights"])))

def booster_json_and_meta(model):
    booster = model.get_booster()
    j = json.loads(booster.save_raw(raw_format="json").decode("utf-8"))
    lp = j["learner"]["learner_model_param"]
    raw = str(lp["base_score"]).strip("[] \t\r\n")
    bs_list = [float(x.strip()) for x in raw.split(",")]
    lr = float(model.get_params().get("learning_rate") or 0.05)
    return j, bs_list, lr

def export_softprob(clf, K, out_prefix, feat_count):
    j, bs_list, lr = booster_json_and_meta(clf)
    all_trees = j["learner"]["gradient_booster"]["model"]["trees"]
    rounds = len(all_trees) // K
    assert len(bs_list) == K
    for k in range(K):
        idx = [r * K + k for r in range(rounds)]
        write_plxgb(j, bs_list[k], lr, f"{out_prefix}_class{k}.plxgb",
                    trees_filter=idx, feat_count=feat_count)

def export_binary(clf, out_path, feat_count):
    """binary:logistic: convert probability base_score → logit space before storing."""
    j, bs_list, lr = booster_json_and_meta(clf)
    p = float(bs_list[0])
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    bs_logit = float(np.log(p / (1.0 - p)))
    write_plxgb(j, bs_logit, lr, out_path, feat_count=feat_count)

def export_regressor(reg, out_path, feat_count):
    j, bs_list, lr = booster_json_and_meta(reg)
    write_plxgb(j, bs_list[0], lr, out_path, feat_count=feat_count)


# ---------- Decomposed training (same as before) ----------
def train_3class(X, d_arr, tau, n):
    cls = np.where(d_arr < -tau, CRUSH, np.where(d_arr > tau, BOOST, NEU)).astype(np.int32)
    clf = mkclf(n, 3).fit(X, cls, verbose=False)
    mc = cls == CRUSH
    rc = mkreg(n).fit(X[mc], -d_arr[mc], verbose=False)
    mb = cls == BOOST
    rb = mkreg(n).fit(X[mb], d_arr[mb], verbose=False)
    return clf, rc, rb

def train_2class(X, y_arr, tau, n):
    cls = (y_arr > tau).astype(np.int32)
    clf = mkclf(n, 2).fit(X, cls, verbose=False)
    m = cls == 1
    reg = mkreg(n).fit(X[m], y_arr[m], verbose=False)
    return clf, reg


# ---------- Test-vector emission ----------
def dump_test_vectors(X_va, head_name, models, specs, out_path, n=16):
    rng = np.random.RandomState(42)
    idx = rng.choice(len(X_va), size=n, replace=False)
    Xs = X_va[idx]
    vecs = []
    for i, x in enumerate(Xs):
        rec = {"index": int(idx[i]), "features": x.astype(float).tolist()}
        if specs["type"] == "3class":
            clf, rc, rb = models
            proba = clf.predict_proba(x.reshape(1, -1))[0]
            mag_c = max(0.0, min(specs["max_crush_mag"], float(rc.predict(x.reshape(1, -1))[0])))
            mag_b = max(0.0, min(specs["max_boost_mag"], float(rb.predict(x.reshape(1, -1))[0])))
            cls_idx = int(np.argmax(proba))
            maxp = float(np.max(proba))
            hard_d = (-mag_c if cls_idx == 0 else (mag_b if cls_idx == 2 else 0.0))
            soft_d = float(proba[2] * mag_b - proba[0] * mag_c)
            gated_d = hard_d if maxp >= specs["conf_threshold"] else soft_d
            out = float(specs["center"] + gated_d)
            out = max(specs["center"] + specs["lo"], min(specs["center"] + specs["hi"], out))
            rec["proba"] = [float(p) for p in proba]
            rec["mag_crush"] = mag_c
            rec["mag_boost"] = mag_b
            rec["gated_output"] = out
        elif specs["type"] == "2class":
            clf, reg = models
            p1 = float(clf.predict_proba(x.reshape(1, -1))[0, 1])
            mag = max(0.0, min(specs["max_mag"], float(reg.predict(x.reshape(1, -1))[0])))
            conf = (p1 >= 0.6) or (p1 <= 0.4)
            hard = mag if p1 >= 0.5 else 0.0
            soft = p1 * mag
            gated = hard if conf else soft
            rec["p_lift"] = p1
            rec["mag"] = mag
            rec["gated_output"] = float(gated)
        vecs.append(rec)
    with open(out_path, "w") as f:
        json.dump({"head": head_name, "spec": specs, "vectors": vecs}, f, indent=2)
    log(f"  wrote test vectors to {out_path}  ({n} samples)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trees", type=int, default=300)
    ap.add_argument("--out-dir", default=str(Path.home() / "mnt" / "unplugged-rk3588"
                                             / "native" / "models_decomposed_86"))
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    cache = Path.home() / "comparison_cache"
    log(f"Loading cache...")
    tr = np.load(cache / "train.npz", allow_pickle=True)
    va = np.load(cache / "val.npz",   allow_pickle=True)
    X_tr = drop_bars(tr["X"])
    X_va = drop_bars(va["X"])
    X_tr_spec = add_spec_sparsity(X_tr)
    X_va_spec = add_spec_sparsity(X_va)
    log(f"  base 86 features: X_tr={X_tr.shape}  X_va={X_va.shape}")
    log(f"  with spec_sparsity: X_tr_spec={X_tr_spec.shape}  X_va_spec={X_va_spec.shape}")

    N_FEAT = 86
    N_FEAT_SPEC = 87
    all_manifests = {}

    # HIGHLIGHT
    log("\nHIGHLIGHT (3-class, 86 features)...")
    clf, rc, rb = train_3class(X_tr, tr["y_hi"], tau=0.02, n=args.n_trees)
    export_softprob(clf, 3, str(out / "highlight_cls3"), feat_count=N_FEAT)
    export_regressor(rc, str(out / "highlight_mag_crush.plxgb"), feat_count=N_FEAT)
    export_regressor(rb, str(out / "highlight_mag_boost.plxgb"), feat_count=N_FEAT)
    spec_h = {"type":"3class","head":"highlight","num_class":3,
              "feature_count":N_FEAT,"feature_variant":"base86",
              "center":0.0,"lo":-0.30,"hi":0.50,
              "max_crush_mag":0.30,"max_boost_mag":0.50,
              "neutral_tau":0.02,"conf_threshold":0.55,
              "files":["highlight_cls3_class0.plxgb","highlight_cls3_class1.plxgb",
                       "highlight_cls3_class2.plxgb","highlight_mag_crush.plxgb",
                       "highlight_mag_boost.plxgb"]}
    with open(out / "highlight_manifest.json","w") as f: json.dump(spec_h, f, indent=2)
    dump_test_vectors(X_va, "highlight", (clf, rc, rb), spec_h, out / "highlight_test_vectors.json")
    all_manifests["highlight"] = spec_h

    # SHADOW
    log("\nSHADOW (2-class, 86 features)...")
    clf, rg = train_2class(X_tr, tr["y_sh"], tau=0.02, n=args.n_trees)
    export_binary(clf, str(out / "shadow_clsBin.plxgb"), feat_count=N_FEAT)
    export_regressor(rg, str(out / "shadow_mag.plxgb"), feat_count=N_FEAT)
    spec_s = {"type":"2class","head":"shadow","num_class":2,
              "feature_count":N_FEAT,"feature_variant":"base86",
              "hi":0.40,"max_mag":0.40,
              "neutral_tau":0.02,"conf_lo":0.40,"conf_hi":0.60,
              "files":["shadow_clsBin.plxgb","shadow_mag.plxgb"]}
    with open(out / "shadow_manifest.json","w") as f: json.dump(spec_s, f, indent=2)
    dump_test_vectors(X_va, "shadow", (clf, rg), spec_s, out / "shadow_test_vectors.json")
    all_manifests["shadow"] = spec_s

    # GAMMA
    log("\nGAMMA (3-class, 86 features, center=1.0)...")
    d_tr = tr["y_g"] - 1.0
    clf, rc, rb = train_3class(X_tr, d_tr, tau=0.02, n=args.n_trees)
    export_softprob(clf, 3, str(out / "gamma_cls3"), feat_count=N_FEAT)
    export_regressor(rc, str(out / "gamma_mag_crush.plxgb"), feat_count=N_FEAT)
    export_regressor(rb, str(out / "gamma_mag_boost.plxgb"), feat_count=N_FEAT)
    spec_g = {"type":"3class","head":"gamma","num_class":3,
              "feature_count":N_FEAT,"feature_variant":"base86",
              "center":1.0,"lo":-0.5,"hi":0.5,
              "max_crush_mag":0.5,"max_boost_mag":0.5,
              "neutral_tau":0.02,"conf_threshold":0.55,
              "files":["gamma_cls3_class0.plxgb","gamma_cls3_class1.plxgb",
                       "gamma_cls3_class2.plxgb","gamma_mag_crush.plxgb",
                       "gamma_mag_boost.plxgb"]}
    with open(out / "gamma_manifest.json","w") as f: json.dump(spec_g, f, indent=2)
    dump_test_vectors(X_va, "gamma", (clf, rc, rb), spec_g, out / "gamma_test_vectors.json")
    all_manifests["gamma"] = spec_g

    # MC STRENGTH — uses the 87-feature matrix (86 + spec_sparsity)
    log("\nMC STRENGTH (2-class, 87 features = 86 + spec_sparsity)...")
    y_mc_tr = np.load(cache / "train_mc_target_v2.npy")
    clf, rg = train_2class(X_tr_spec, y_mc_tr, tau=0.05, n=args.n_trees)
    export_binary(clf, str(out / "mc_strength_clsBin.plxgb"), feat_count=N_FEAT_SPEC)
    export_regressor(rg, str(out / "mc_strength_mag.plxgb"), feat_count=N_FEAT_SPEC)
    spec_m = {"type":"2class","head":"mc_strength","num_class":2,
              "feature_count":N_FEAT_SPEC,"feature_variant":"base86_plus_spec_sparsity",
              "hi":0.50,"max_mag":0.50,
              "neutral_tau":0.05,"conf_lo":0.40,"conf_hi":0.60,
              "note":"Caller must pass 86 base features + spec_sparsity as feature index 86",
              "spec_sparsity_formula":"maxscl × (1 − fraction_bright_pixels)",
              "files":["mc_strength_clsBin.plxgb","mc_strength_mag.plxgb"]}
    with open(out / "mc_strength_manifest.json","w") as f: json.dump(spec_m, f, indent=2)
    dump_test_vectors(X_va_spec, "mc_strength", (clf, rg), spec_m, out / "mc_strength_test_vectors.json")
    all_manifests["mc_strength"] = spec_m

    # Top-level manifest documenting the feature contract
    top = {
        "feature_contract": {
            "base_feature_count": 86,
            "dropped_from_v1": ["top_bar_norm (was idx 85)","bottom_bar_norm (was idx 86)"],
            "layout_description": (
                "Index 0: maxscl; 1: average_maxrgb; 2: fraction_bright_pixels; "
                "3-8: distrib_val_3..8; "
                "9-26: zone_mean_3x3_* + zone_max_3x3_* (18 features); "
                "27-76: zone_mean_5x5_* + zone_max_5x5_* (50 features); "
                "77-84: spline_km_0..7 (8 features); "
                "85: _compression_strength (= 0.5444 / max(maxscl, 1e-6))"
            ),
            "mc_strength_extra": "86: spec_sparsity = maxscl × (1 − fraction_bright_pixels)"
        },
        "heads": all_manifests
    }
    with open(out / "heads_manifest.json","w") as f: json.dump(top, f, indent=2)
    log(f"\nAll models written to {out}")
    for p in sorted(out.iterdir()):
        log(f"  {p.name:<42s} {p.stat().st_size:>10,d} bytes")


if __name__ == "__main__":
    main()
