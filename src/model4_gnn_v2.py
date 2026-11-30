"""
model4_gnn_v2.py
=================
Tower 3 -- Structural GNN Proxy, rebuilt on v2.

Spectral graph features (PageRank, HITS, Katz, clustering, betweenness,
in/out volume) from shared_preprocessing_v2.DatasetV2.graph_splits(),
concatenated with the tabular (incl. registry/HSN-derived) features, fed
into XGBoost. This tower was verified via a controlled comparison to be
split-strategy-critical: under split_supplier the graph MUST be
built from the full combined transaction graph (DatasetV2 already does
this correctly) or every supplier-side graph feature is a frozen constant
for 100% of val/test rows.

Changes from v1 (model4_gnn.py)
--------------------------------
* Leakage-free-AND-correct graph construction (see shared_preprocessing_v2).
* Registry/HSN-derived tabular features included (F6/F9 signal).
* Validation-based early stopping (v1 fit a fixed n_estimators with no
  held-out tuning signal at all -- there was no val set in v1).
* Class imbalance via sample_weight="balanced" (same as baselines.py),
  consistent with the rest of this pipeline -- no SMOTE.
* Saves TRAIN, VAL and TEST probabilities for fusion (matching Tower 1 and
  the rule-based detector's output format/column naming).

Run (from src/):
    python model4_gnn_v2.py                       # full run
    python model4_gnn_v2.py --sample 20000         # quick smoke test
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight

from config import DATA_DIR, CLASS_NAMES, NUM_CLASSES, SEED, out_path
from shared_preprocessing_v2 import DatasetV2
from evaluation import evaluate, save_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split_supplier",
                     choices=["split_supplier", "split_time"])
    ap.add_argument("--sample", type=int, default=None,
                     help="subsample TRAINING rows for a quick smoke test")
    ap.add_argument("--n-estimators", type=int, default=1500)
    ap.add_argument("--early-stopping-rounds", type=int, default=80)
    ap.add_argument("--warmup-rounds", type=int, default=150,
                     help="minimum rounds trained before early stopping is "
                          "allowed to lock in a checkpoint. On some "
                          "machine/xgboost-version combinations, validation "
                          "macro-F1 can look artificially good at round 0 and "
                          "then decline -- xgboost's own early_stopping_rounds "
                          "would stop immediately and keep that fluke. This "
                          "forces a minimum amount of real training first and "
                          "tracks the GLOBAL BEST checkpoint across the whole "
                          "run, not just whichever round happened to come first.")
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--learning-rate", type=float, default=0.03)
    ap.add_argument("--chunk-size", type=int, default=25,
                     help="rounds trained per chunk before re-checking val macro-F1")
    ap.add_argument("--n-jobs", type=int, default=4,
                     help="fixed (not 'all cores') for more consistent, less "
                          "thread-order-dependent runs: xgboost's "
                          "hist method's float summation order can vary with "
                          "thread count, causing meaningfully different early "
                          "trees between machines/runs even with the same seed")
    args = ap.parse_args()

    print("\n" + "=" * 60)
    print("  TOWER 3 — Structural GNN Proxy (v2)")
    print("=" * 60)

    # ── 1. Load + leakage-free (and split-strategy-correct) graph features ────
    print(f"\n[1/5] Loading data (split={args.split}) ...")
    ds = DatasetV2(DATA_DIR, split_col=args.split)
    train_df, val_df, test_df = ds.graph_splits(split_col=args.split)
    feats = ds.TABULAR_FEATURES + ds.GRAPH_FEATURES

    if args.sample:
        parts = []
        for cls, g in train_df.groupby("label_encoded"):
            n = min(len(g), max(1, int(args.sample * len(g) / len(train_df))))
            parts.append(g.sample(n, random_state=SEED))
        train_df = pd.concat(parts, ignore_index=True)
        print(f"  [--sample] using {len(train_df):,} of the full training set")

    X_train, y_train = ds.get_X_y(train_df, feats)
    X_val, y_val = ds.get_X_y(val_df, feats)
    X_test, y_test = ds.get_X_y(test_df, feats)
    print(f"  train={len(X_train):,}  val={len(X_val):,}  test={len(X_test):,}  "
          f"features={len(feats)} (tabular={len(ds.TABULAR_FEATURES)}, "
          f"graph={len(ds.GRAPH_FEATURES)})")

    # ── 2. Class weights (sample_weight, NOT SMOTE) ─────────────────────────────
    print("\n[2/5] Computing balanced sample weights ...")
    sw_train = compute_sample_weight("balanced", y_train)

    # ── 3. Train with early stopping on VALIDATION MACRO-F1, not log-loss ──────
    # Why: a first attempt early-stopped on val mlogloss ran 788 rounds and DID
    # raise overall Macro F1 (0.640 -> 0.703), but at the cost of recall on
    # exactly the classes that matter most for a fraud detector: F3 Circular
    # Trading recall fell 0.681 -> 0.237, F4 HSN Mismatch 0.955 -> 0.511. Log-
    # loss rewards the model for becoming very confident on the 86.5%-share
    # Normal class and the already-easy classes; with sample_weight="balanced"
    # it can still push the model to grow steadily MORE conservative about
    # flagging ambiguous minority classes the longer it trains, since a
    # confident-wrong prediction costs more log-loss than a missed recall.
    # Tracking macro-F1 directly (via XGBoost's custom_metric + maximize=True)
    # keeps the checkpoint the one that actually balances all eleven classes,
    # matching what Table 2/3 report and what the professor's balanced-
    # accuracy framing is checking for -- not a proxy that can diverge from it.
    print(f"\n[3/5] Training XGBoost (max {args.n_estimators} rounds, "
          f"early stop on val macro-F1, patience {args.early_stopping_rounds}) ...")

    def macro_f1_eval(preds: np.ndarray, dmat: xgb.DMatrix):
        labels = dmat.get_label().astype(int)
        pred_labels = preds.reshape(-1, NUM_CLASSES).argmax(axis=1)
        f1 = f1_score(labels, pred_labels, average="macro",
                       labels=range(NUM_CLASSES), zero_division=0)
        return "macro_f1", f1

    dtrain = xgb.DMatrix(X_train, label=y_train, weight=sw_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    params = dict(objective="multi:softprob", num_class=NUM_CLASSES,
                  max_depth=args.max_depth, learning_rate=args.learning_rate,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                  gamma=0.05, tree_method="hist", seed=SEED, nthread=args.n_jobs)

    # Manual chunked training loop, robust to an early (round-0-ish) fluke
    # being mistaken for the true best checkpoint -- see --warmup-rounds help
    # text above for why this replaces a single xgb.train(early_stopping_
    # rounds=...) call. Tracks the GLOBAL best macro-F1 across the whole run,
    # and only allows early stopping to trigger once past the warm-up point.
    t0 = time.time()
    booster = None
    best_f1, best_round, best_booster_bytes = -1.0, -1, None
    bad_chunks, round_count = 0, 0
    patience_chunks = max(1, args.early_stopping_rounds // args.chunk_size)
    while round_count < args.n_estimators:
        this_chunk = min(args.chunk_size, args.n_estimators - round_count)
        booster = xgb.train(params, dtrain, num_boost_round=this_chunk,
                             xgb_model=booster, verbose_eval=False)
        round_count += this_chunk
        prob = booster.predict(dval)
        pred_labels = prob.argmax(axis=1)
        f1 = f1_score(y_val.values, pred_labels, average="macro",
                       labels=range(NUM_CLASSES), zero_division=0)
        print(f"  round {round_count:4d}: val_macro_F1={f1:.4f}"
              + ("  <- new best" if f1 > best_f1 else ""))
        if f1 > best_f1:
            best_f1, best_round = f1, round_count
            best_booster_bytes = booster.save_raw()
            bad_chunks = 0
        elif round_count > args.warmup_rounds:
            bad_chunks += 1
            if bad_chunks >= patience_chunks:
                print(f"  Early stopping after {args.warmup_rounds} warm-up "
                      f"rounds + {bad_chunks} chunks with no improvement.")
                break

    booster = xgb.Booster()
    booster.load_model(bytearray(best_booster_bytes))
    print(f"  trained to round {round_count} in {time.time()-t0:.1f}s "
          f"(restored best checkpoint: round {best_round}, val macro-F1={best_f1:.4f})")

    class _BoosterWrapper:      # minimal shim so the rest of the script (which
        def __init__(self, bst):   # expects .predict_proba / .feature_importances_
            self.bst = bst
        def predict_proba(self, X):
            return self.bst.predict(xgb.DMatrix(X))
        @property
        def feature_importances_(self):
            # get_score() keys by the DMatrix's actual column NAMES (since
            # X_train is a DataFrame), not f0/f1/... -- verified directly
            # against this xgboost version before relying on it here.
            score = self.bst.get_score(importance_type="gain")
            return np.array([score.get(f, 0.0) for f in feats])
        def save_model(self, path):
            self.bst.save_model(path)

    clf = _BoosterWrapper(booster)

    # ── 4. Save probabilities (train/val/test) for fusion ───────────────────────
    print("\n[4/5] Saving probabilities ...")
    for name, X, y, ids in (
        ("train", X_train, y_train, train_df.Invoice_Number),
        ("val", X_val, y_val, val_df.Invoice_Number),
        ("test", X_test, y_test, test_df.Invoice_Number),
    ):
        prob = clf.predict_proba(X)
        out = pd.DataFrame(prob, columns=[f"GNN_{c}" for c in CLASS_NAMES])
        out.insert(0, "Invoice_Number", ids.values)
        out["true_label"] = y.values
        out.to_csv(out_path("probabilities", f"model4_gnn_v2_{args.split}_{name}_probabilities.csv"),
                   index=False)
        print(f"  saved {name} probabilities: {out.shape}")

    clf.save_model(out_path("models", f"model4_gnn_v2_{args.split}.json"))

    # ── 5. Evaluation ───────────────────────────────────────────────────────────
    print("\n[5/5] Test-set evaluation")
    test_prob = clf.predict_proba(X_test)
    res = evaluate(y_test.values, test_prob, CLASS_NAMES)
    save_eval(res, out_path("towers"), f"tower3_gnn_{args.split}")

    # Feature importance plot -- is the model actually using the graph features,
    # or just tabular? Worth a look, especially for F3 Circular Trading, which
    # graph structure should be most relevant for.
    feat_imp = pd.Series(clf.feature_importances_, index=feats).sort_values(ascending=False)
    feat_imp.to_csv(out_path("towers", f"tower3_gnn_{args.split}_feature_importance.csv"))
    fig, ax = plt.subplots(figsize=(10, 9))
    colors = ["mediumpurple" if f in ds.GRAPH_FEATURES else "steelblue" for f in feat_imp.head(20).index]
    feat_imp.head(20).plot(kind="barh", ax=ax, color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("XGBoost Feature Importance")
    ax.set_title("Tower 3 — Top 20 Features (purple = graph, blue = tabular)")
    plt.tight_layout()
    plt.savefig(out_path("towers", f"tower3_gnn_{args.split}_feature_importance.png"), dpi=150)
    plt.close()
    print(f"\n  Top 5 features: {list(feat_imp.head(5).index)}")
    print(f"  Graph features in top 20: "
          f"{sum(1 for f in feat_imp.head(20).index if f in ds.GRAPH_FEATURES)}/20")

    print("\n  Tower 3 (GNN Proxy v2) complete.\n")


if __name__ == "__main__":
    main()
