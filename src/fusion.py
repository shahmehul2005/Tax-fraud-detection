"""
fusion.py
=========
Three-source-plus-rules fusion: combines the Rule-Based Detector (F5/F6/F9)
with Tower 1 (MLP), Tower 2 (LSTM), and Tower 3 (GNN-proxy) via an XGBoost
meta-classifier ("Attention Fusion" in the report's own terminology -- the
meta-classifier learns per-class trust weights across sources).

LEAKAGE FIX (the specific thing your professor flagged)
-----------------------------------------------------------
- TRAIN meta-features come from generate_oof_train_probs.py's out-of-fold
  files -- every tower's train-row prediction comes from a fold-model that
  never saw that row during training.
- VAL/TEST meta-features are the ALREADY-saved probability files from each
  tower's own script -- these were already leak-free (val/test rows were
  never used to fit those models), so they're reused directly, not
  regenerated.
- Rule-based detector needs none of this -- it's deterministic, not
  trained, so its existing train/val/test files are leak-free by
  construction.

Prerequisites (run first, in order):
    python rule_based_detector.py
    python model1_mlp_v2.py
    python model3_lstm_v2.py
    python model4_gnn_v2.py
    python generate_oof_train_probs.py

Run (from src/):
    python fusion.py
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight

from config import CLASS_NAMES, NUM_CLASSES, SEED, out_path
from evaluation import evaluate, save_eval, binary_from_multiclass, compare_models

SOURCES = {         # tag -> (train filename, val/test filename, column prefix)
    "RULE": ("rule_based_{split}_{part}_probabilities.csv",
             "rule_based_{split}_{part}_probabilities.csv", "RULE_"),
    "MLP":  ("model1_mlp_v2_{split}_train_oof_probabilities.csv",
             "model1_mlp_v2_{split}_{split2}_probabilities.csv", "MLP_"),
    "LSTM": ("model3_lstm_v2_{split}_train_oof_probabilities.csv",
             "model3_lstm_v2_{split}_{split2}_probabilities.csv", "LSTM_"),
    "GNN":  ("model4_gnn_v2_{split}_train_oof_probabilities.csv",
             "model4_gnn_v2_{split}_{split2}_probabilities.csv", "GNN_"),
}


def load_source(tag, part, split_col):
    """part: 'train' | 'val' | 'test'"""
    train_fname, other_fname, prefix = SOURCES[tag]
    if tag == "RULE":
        # rule_based_detector.py now parametrizes its filenames the same way
        # all other towers do: rule_based_{split_col}_{part}_probabilities.csv
        fname = train_fname.format(split=split_col, part=part)
    elif part == "train":
        fname = train_fname.format(split=split_col)
    else:
        fname = other_fname.format(split=split_col, split2=part)
    df = pd.read_csv(out_path("probabilities", fname))
    cols = [f"{prefix}{c}" for c in CLASS_NAMES]
    return df[["Invoice_Number"] + cols + ["true_label"]].rename(columns={"true_label": f"_y_{tag}"})


def build_meta_features(part, split_col):
    frames = {tag: load_source(tag, part, split_col) for tag in SOURCES}
    expected_n = len(frames["RULE"])       # rule-based always covers every invoice in the split
    for tag, f in frames.items():
        if len(f) != expected_n:
            raise ValueError(f"{part}/{tag}: {len(f)} rows, expected {expected_n} (RULE's count) "
                              f"-- a source's saved file is incomplete or from a different run")

    merged = frames["RULE"].drop(columns=[c for c in frames["RULE"].columns if c.startswith("_y_")])
    for tag, f in frames.items():
        if tag == "RULE":
            continue
        merged = merged.merge(f.drop(columns=[c for c in f.columns if c.startswith("_y_")]),
                               on="Invoice_Number", how="inner")
    if len(merged) != expected_n:
        raise ValueError(f"{part}: merge produced {len(merged)} rows, expected {expected_n} "
                          f"-- sources disagree on which Invoice_Numbers exist (check each "
                          f"source was run on the same dataset/split)")

    # true label: every source's _y_ column must agree, not just the first one
    y_ref = frames["RULE"][f"_y_RULE"].rename("y").to_frame()
    y_ref["Invoice_Number"] = frames["RULE"]["Invoice_Number"]
    for tag, f in frames.items():
        if tag == "RULE":
            continue
        check = f[["Invoice_Number", f"_y_{tag}"]].merge(y_ref, on="Invoice_Number")
        mismatches = (check[f"_y_{tag}"] != check["y"]).sum()
        if mismatches:
            raise ValueError(f"{part}/{tag}: {mismatches} rows have a true_label that disagrees "
                              f"with the rule-based detector's -- sources are out of sync")

    y = merged.merge(y_ref, on="Invoice_Number")["y"].values
    ids = merged.Invoice_Number.values
    feat_cols = [c for c in merged.columns if c != "Invoice_Number"]
    X = merged[feat_cols].values.astype(np.float32)
    assert not np.isnan(X).any(), f"NaNs in {part} meta-features after all checks -- unexpected"
    return X, y, ids, feat_cols


def sample_weights(y, mode):
    """Class weighting for the META-classifier: raw 'balanced' (~100x spread) pushes it
    to flag rare classes very readily; 'sqrt' compresses that; 'none' leaves priors."""
    w = compute_sample_weight("balanced", y)
    return w if mode == "balanced" else (np.sqrt(w) if mode == "sqrt" else np.ones_like(w))


def adjust_probs(prob, offsets):
    """Re-weight class probabilities by exp(offset) and renormalise, so that every
    downstream metric (argmax, binary collapse, PR-AUC) sees the calibrated output."""
    p = np.clip(prob, 1e-9, 1.0) * np.exp(offsets)[None, :]
    return p / p.sum(axis=1, keepdims=True)


def tune_offsets(prob, y, grid=np.arange(-2.0, 2.01, 0.25), passes=3):
    """Per-class log-offsets that maximise macro-F1 on VALIDATION data (coordinate ascent).
    Only 11 scalars are fitted on ~70k rows, and the test set is never touched."""
    logp = np.log(np.clip(prob, 1e-9, 1.0))
    b = np.zeros(NUM_CLASSES)
    score = lambda off: f1_score(y, (logp + off).argmax(axis=1), average="macro",
                                 labels=range(NUM_CLASSES), zero_division=0)
    best = score(b)
    for _ in range(passes):
        for c in range(NUM_CLASSES):
            for v in grid:
                trial = b.copy(); trial[c] = v
                f = score(trial)
                if f > best + 1e-5:
                    best, b = f, trial
    return b, best


def summarize(y, prob):
    r = evaluate(y, prob, CLASS_NAMES)
    pc = r.per_class["F1-Score"]
    return {"MacroF1": r.overall["Macro_F1"], "BalAcc": r.overall["Balanced_Accuracy"],
            "Acc": r.overall["Accuracy"], "F3": pc["F3_Circular_Trading"], "F4": pc["F4_HSN_Mismatch"],
            "F8": pc["F8_Excessive_Discount"], "HitRun": pc["Temporal_Hit_and_Run"]}


def run_sweep(X_train, y_train, X_val, y_val, X_test, y_test, args):
    """Compare meta weighting x val-tuned offsets. Choose by VAL macro-F1 only."""
    cols = list(range(X_train.shape[1]))
    rows = []
    for mode in ("balanced", "sqrt", "none"):
        vp, tp = fit_meta(X_train, y_train, X_val, y_val, X_test, cols, args.n_estimators,
                          args.warmup_rounds, args.chunk_size, args.early_stopping_rounds,
                          args.max_depth, args.learning_rate, weight_mode=mode)
        offs, _ = tune_offsets(vp, y_val)
        for tag, v, t in (("as trained", vp, tp), ("+ val-tuned offsets", adjust_probs(vp, offs), adjust_probs(tp, offs))):
            sv, st = summarize(y_val, v), summarize(y_test, t)
            rows.append({"Meta weighting": mode, "Offsets": tag, "Val_MacroF1": sv["MacroF1"],
                         "Test_MacroF1": st["MacroF1"], "Test_BalAcc": st["BalAcc"], "Test_Acc": st["Acc"],
                         "Test_F3": st["F3"], "Test_F4": st["F4"], "Test_F8": st["F8"], "Test_HitRun": st["HitRun"]})
        print(f"  finished meta weighting = {mode}")
    table = pd.DataFrame(rows).set_index(["Meta weighting", "Offsets"])
    table.to_csv(out_path("tables", f"fusion_meta_sweep_{args.split}.csv"))
    print("\n" + table.round(4).to_string())
    base = table.xs("as trained", level="Offsets")["Val_MacroF1"]
    print(f"\nBest meta weighting by VALIDATION macro-F1 (offsets off): {base.idxmax()}  ({base.max():.4f})")
    print(f"Next: python fusion.py --meta-weight {base.idxmax()} --calibrate     (final tables)")


def fit_meta(X_tr, y_tr, X_va, y_va, X_te, cols, n_estimators, warmup, chunk, patience_rounds,
             max_depth, learning_rate, weight_mode="balanced"):
    """Train one meta-classifier on a column subset (same chunked, warm-up-protected
    macro-F1 early stopping as the main fusion run) and return TEST probabilities."""
    sw = sample_weights(y_tr, weight_mode)
    dtr = xgb.DMatrix(X_tr[:, cols], label=y_tr, weight=sw)
    dva = xgb.DMatrix(X_va[:, cols], label=y_va)
    dte = xgb.DMatrix(X_te[:, cols])
    params = dict(objective="multi:softprob", num_class=NUM_CLASSES, max_depth=max_depth,
                  learning_rate=learning_rate, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=3, gamma=0.05, tree_method="hist", seed=SEED, nthread=4)
    booster, best_f1, best_bytes, bad, rounds = None, -1.0, None, 0, 0
    patience_chunks = max(1, patience_rounds // chunk)
    while rounds < n_estimators:
        booster = xgb.train(params, dtr, num_boost_round=chunk, xgb_model=booster, verbose_eval=False)
        rounds += chunk
        f1 = f1_score(y_va, booster.predict(dva).argmax(axis=1), average="macro",
                      labels=range(NUM_CLASSES), zero_division=0)
        if f1 > best_f1:
            best_f1, best_bytes, bad = f1, booster.save_raw(), 0
        elif rounds > warmup:
            bad += 1
            if bad >= patience_chunks:
                break
    best = xgb.Booster()
    best.load_model(bytearray(best_bytes))
    return best.predict(dva), best.predict(dte)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split_supplier", choices=["split_supplier", "split_time"])
    ap.add_argument("--n-estimators", type=int, default=600)
    ap.add_argument("--warmup-rounds", type=int, default=80)
    ap.add_argument("--early-stopping-rounds", type=int, default=50)
    ap.add_argument("--chunk-size", type=int, default=20)
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--meta-weight", default="balanced", choices=["balanced", "sqrt", "none"],
                    help="class weighting for the meta-classifier (see --sweep)")
    ap.add_argument("--calibrate", action="store_true",
                    help="apply per-class offsets tuned on VALIDATION to the test probabilities")
    ap.add_argument("--sweep", action="store_true",
                    help="compare meta weightings and val-tuned offsets, then exit")
    ap.add_argument("--ablation", action="store_true",
                    help="also retrain fusion with each source removed in turn, to show what each source adds")
    args = ap.parse_args()

    print("\n" + "=" * 60)
    print("  FUSION — Attention Fusion Meta-Classifier")
    print("=" * 60)

    print("\n[1/5] Loading and merging all 4 sources (train=OOF, val/test=already leak-free) ...")
    X_train, y_train, ids_train, feat_cols = build_meta_features("train", args.split)
    X_val, y_val, ids_val, _ = build_meta_features("val", args.split)
    X_test, y_test, ids_test, _ = build_meta_features("test", args.split)
    print(f"  train={X_train.shape}  val={X_val.shape}  test={X_test.shape}  "
          f"meta-features={len(feat_cols)} (4 sources x 11 classes)")

    if args.sweep:
        print("\n[sweep] meta weighting x val-tuned offsets (choose by VALIDATION macro-F1, not test) ...")
        run_sweep(X_train, y_train, X_val, y_val, X_test, y_test, args)
        return

    print("\n[2/5] Training XGBoost meta-classifier (chunked, warm-up protected -- see model4_gnn_v2.py "
          "for why this replaces a single early_stopping_rounds call) ...")
    sw_train = sample_weights(y_train, args.meta_weight)
    dtrain = xgb.DMatrix(X_train, label=y_train, weight=sw_train, feature_names=feat_cols)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=feat_cols)
    dtest = xgb.DMatrix(X_test, label=y_test, feature_names=feat_cols)
    params = dict(objective="multi:softprob", num_class=NUM_CLASSES,
                  max_depth=args.max_depth, learning_rate=args.learning_rate,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                  gamma=0.05, tree_method="hist", seed=SEED, nthread=4)

    booster, best_f1, best_round, best_bytes = None, -1.0, -1, None
    bad_chunks, round_count = 0, 0
    patience_chunks = max(1, args.early_stopping_rounds // args.chunk_size)
    while round_count < args.n_estimators:
        this_chunk = min(args.chunk_size, args.n_estimators - round_count)
        booster = xgb.train(params, dtrain, num_boost_round=this_chunk,
                             xgb_model=booster, verbose_eval=False)
        round_count += this_chunk
        f1 = f1_score(y_val, booster.predict(dval).argmax(axis=1), average="macro",
                       labels=range(NUM_CLASSES), zero_division=0)
        print(f"  round {round_count:4d}: val_macro_F1={f1:.4f}" + ("  <- new best" if f1 > best_f1 else ""))
        if f1 > best_f1:
            best_f1, best_round, best_bytes = f1, round_count, booster.save_raw()
            bad_chunks = 0
        elif round_count > args.warmup_rounds:
            bad_chunks += 1
            if bad_chunks >= patience_chunks:
                print(f"  Early stopping (warm-up {args.warmup_rounds} + {bad_chunks} chunks no improvement).")
                break

    booster = xgb.Booster()
    booster.load_model(bytearray(best_bytes))
    print(f"  restored checkpoint: round {best_round}, val macro-F1={best_f1:.4f}")
    booster.save_model(out_path("models", f"fusion_meta_{args.split}.json"))

    # ── 3. Evaluate ──────────────────────────────────────────────────────────────
    print("\n[3/5] Test-set evaluation (multiclass)")
    test_prob = booster.predict(dtest)
    if args.calibrate:
        offsets, vf = tune_offsets(booster.predict(dval), y_val)
        test_prob = adjust_probs(test_prob, offsets)
        print(f"  val-tuned class offsets applied (val macro-F1 {best_f1:.4f} -> {vf:.4f}): "
              + ", ".join(f"{CLASS_NAMES[i].split('_')[0]}{offsets[i]:+.2f}" for i in range(NUM_CLASSES) if offsets[i]))
    res = evaluate(y_test, test_prob, CLASS_NAMES)
    save_eval(res, out_path("tables"), f"fusion_{args.split}")

    print("\n[4/5] Test-set evaluation (binary: Normal vs Fraud)")
    # Hard collapse of the 11-way argmax (v1's convention) so the binary table is
    # consistent with the multiclass one; 1-P(Normal) is used only for PR-AUC.
    yb, pb, yb_pred = binary_from_multiclass(y_test, test_prob, normal_idx=CLASS_NAMES.index("Normal"))
    res_bin = evaluate(yb, pb, ["Normal", "Fraud"], y_pred_override=yb_pred)
    save_eval(res_bin, out_path("tables"), f"fusion_binary_{args.split}")

    # ── 5. Table 2: compare every tower against fusion on the SAME test set ────
    print("\n[5/5] Table 2 — all sources vs fusion")
    preds = {"Rule-Based Detector": (y_test, load_source("RULE", "test", args.split)
             .set_index("Invoice_Number").loc[ids_test, [f"RULE_{c}" for c in CLASS_NAMES]].values)}
    for tag, name in [("MLP", "Tabular MLP Tower"), ("LSTM", "Temporal BiLSTM Tower"),
                       ("GNN", "Structural/Graph Tower")]:
        src = load_source(tag, "test", args.split).set_index("Invoice_Number")
        preds[name] = (y_test, src.loc[ids_test, [f"{tag}_{c}" for c in CLASS_NAMES]].values)
    preds["Three-Source Attention Fusion"] = (y_test, test_prob)
    table2 = compare_models(preds, CLASS_NAMES, out_dir=out_path("tables"))
    print(table2.round(4).to_string())

    # ── feature importance: which SOURCE/CLASS combos does fusion trust most? ──
    imp = booster.get_score(importance_type="gain")
    imp_df = pd.Series(imp).sort_values(ascending=False)
    imp_df.to_csv(out_path("tables", f"fusion_{args.split}_feature_importance.csv"))
    fig, ax = plt.subplots(figsize=(10, 9))
    colors = {"RULE_": "seagreen", "MLP_": "steelblue", "LSTM_": "darkorange", "GNN_": "mediumpurple"}
    bar_colors = [next(v for k, v in colors.items() if f.startswith(k)) for f in imp_df.head(25).index]
    imp_df.head(25).plot(kind="barh", ax=ax, color=bar_colors)
    ax.invert_yaxis()
    ax.set_title("Fusion — Top 25 meta-features by gain\n"
                  "(green=Rule, blue=MLP, orange=LSTM, purple=GNN-proxy)")
    plt.tight_layout()
    plt.savefig(out_path("tables", f"fusion_{args.split}_feature_importance.png"), dpi=150)
    plt.close()

    if args.ablation:
        print("\n[ablation] Fusion with each source removed (smaller budget, same early stopping) ...")
        prefixes = {"Rule-Based Detector": "RULE_", "Tabular MLP": "MLP_",
                    "Temporal BiLSTM": "LSTM_", "GNN-proxy": "GNN_"}
        configs = {"All four sources": list(range(len(feat_cols)))}
        for name, pre in prefixes.items():
            configs[f"without {name}"] = [i for i, c in enumerate(feat_cols) if not c.startswith(pre)]
        rows = []
        for name, cols in configs.items():
            _, prob = fit_meta(X_train, y_train, X_val, y_val, X_test, cols,
                            n_estimators=min(args.n_estimators, 240), warmup=60, chunk=20,
                            patience_rounds=40, max_depth=args.max_depth, learning_rate=args.learning_rate,
                            weight_mode=args.meta_weight)
            r = evaluate(y_test, prob, CLASS_NAMES)
            pc = r.per_class["F1-Score"]
            rows.append({"Configuration": name, "Macro_F1": r.overall["Macro_F1"],
                         "Balanced_Acc": r.overall["Balanced_Accuracy"],
                         "F2": pc["F2_Inflated_Value"], "F3": pc["F3_Circular_Trading"],
                         "F4": pc["F4_HSN_Mismatch"], "F5": pc["F5_Duplicate_Invoice"],
                         "Hit_and_Run": pc["Temporal_Hit_and_Run"]})
            print(f"  {name:28s} macro-F1={rows[-1]['Macro_F1']:.4f}")
        abl = pd.DataFrame(rows).set_index("Configuration")
        abl.to_csv(out_path("tables", f"fusion_source_ablation_{args.split}.csv"))
        print("\n" + abl.round(4).to_string())

    print("\n  Fusion complete.\n")


if __name__ == "__main__":
    main()
