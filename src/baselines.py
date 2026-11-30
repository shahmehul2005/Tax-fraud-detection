"""
baselines.py
============
1. Table 1: class distribution across train/val/test, for BOTH split
   strategies (supplier-disjoint and temporal).
2. Table 5: simple baselines (Logistic Regression, Decision Tree,
   Random Forest, XGBoost) on the tabular feature set, evaluated through
   evaluation.py so every number is computed the same way as the towers
   will be later.

Imbalance handling: class weighting only (class_weight="balanced" /
XGBoost sample_weight) -- no SMOTE. SMOTE would
interpolate graph positions and sequence windows that don't correspond to
real suppliers, and would make the tabular tower's training distribution
inconsistent with the other two towers feeding the eventual fusion.

Run (from src/):
    python baselines.py
    python baselines.py --sample 20000       # quick smoke test on a subsample
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

from config import DATA_DIR, OUT_DIR, SPLIT_COL, CLASS_NAMES, SEED, out_path
from shared_preprocessing_v2 import DatasetV2
from evaluation import evaluate, save_eval, compare_models


# ═══════════════════════════════════════════════════════════════════════ Table 1
def build_table1(ds: DatasetV2, split_col: str) -> pd.DataFrame:
    t = pd.crosstab(ds.df["Fraud_Class"], ds.df[split_col])
    t = t.reindex(columns=["train", "val", "test"], fill_value=0)
    t = t.reindex(CLASS_NAMES)                      # fixed, readable row order
    t["Total"] = t.sum(axis=1)
    t["% of Dataset"] = (t["Total"] / t["Total"].sum() * 100).round(2)
    t.index.name = "Class"
    t = t.rename(columns={"train": "Training Samples", "val": "Validation Samples",
                           "test": "Test Samples"})
    total_row = t.sum(numeric_only=True)
    total_row.name = "Total"
    total_row["% of Dataset"] = 100.0
    return pd.concat([t, total_row.to_frame().T])


def run_table1(ds_sup: DatasetV2, ds_time: DatasetV2):
    print("\n" + "=" * 70)
    print("TABLE 1 — Dataset distribution")
    print("=" * 70)
    t1_sup = build_table1(ds_sup, "split_supplier")
    t1_time = build_table1(ds_time, "split_time")
    t1_sup.to_csv(out_path("tables", "table1_supplier_split.csv"))
    t1_time.to_csv(out_path("tables", "table1_temporal_split.csv"))
    print("\n-- supplier-disjoint split --")
    print(t1_sup.to_string())
    print("\n-- temporal split --")
    print(t1_time.to_string())
    return t1_sup, t1_time


# ═══════════════════════════════════════════════════════════════════════ Table 5
def build_models():
    return {
        "Logistic Regression": lambda sw: LogisticRegression(
            max_iter=500, class_weight="balanced", random_state=SEED),
        "Decision Tree": lambda sw: DecisionTreeClassifier(
            max_depth=10, class_weight="balanced", random_state=SEED),
        "Random Forest": lambda sw: RandomForestClassifier(
            n_estimators=200, max_depth=14, class_weight="balanced",
            n_jobs=-1, random_state=SEED),
        "XGBoost": lambda sw: xgb.XGBClassifier(
            objective="multi:softprob", num_class=len(CLASS_NAMES),
            n_estimators=250, max_depth=6, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist",
            eval_metric="mlogloss", random_state=SEED, n_jobs=-1, verbosity=0),
    }


def fit_predict(name, builder, X_train, y_train, X_test):
    sw = compute_sample_weight("balanced", y_train)
    model = builder(sw)
    t0 = time.time()
    if name == "XGBoost":
        model.fit(X_train, y_train, sample_weight=sw)
    else:
        model.fit(X_train, y_train)          # class_weight="balanced" handles it
    dt = time.time() - t0
    y_prob = model.predict_proba(X_test)
    print(f"  {name:22s} fit in {dt:6.1f}s")
    return y_prob, model


def run_baselines(ds: DatasetV2, split_col: str, sample: int = None):
    print("\n" + "=" * 70)
    print(f"TABLE 5 — Simple baselines (split_col={split_col}, tabular features only)")
    print("=" * 70)
    train_df, val_df, test_df = ds.tabular_splits(split_col=split_col)
    if sample:            # quick smoke-test mode: subsample TRAIN only, stratified
        parts = []
        for cls, g in train_df.groupby("label_encoded"):
            n = min(len(g), max(1, int(sample * len(g) / len(train_df))))
            parts.append(g.sample(n, random_state=SEED))
        train_df = pd.concat(parts, ignore_index=True)
        print(f"  [--sample] using {len(train_df):,} of the full training set")
    feats = ds.TABULAR_FEATURES
    X_train, y_train = ds.get_X_y(train_df, feats)
    X_val, y_val = ds.get_X_y(val_df, feats)
    X_test, y_test = ds.get_X_y(test_df, feats)
    X_train_s, X_val_s, X_test_s, _ = ds.scale(X_train, X_val, X_test)
    print(f"  train={len(X_train):,}  val={len(X_val):,}  test={len(X_test):,}  "
          f"features={len(feats)}")

    preds_test, preds_val = {}, {}
    for name, builder in build_models().items():
        Xtr = X_train_s if name == "Logistic Regression" else X_train
        Xte = X_test_s if name == "Logistic Regression" else X_test
        Xva = X_val_s if name == "Logistic Regression" else X_val
        y_prob_test, model = fit_predict(name, builder, Xtr, y_train, Xte)
        y_prob_val = model.predict_proba(Xva)
        preds_test[name] = (y_test.values, y_prob_test)
        preds_val[name] = (y_val.values, y_prob_val)
        res = evaluate(y_test.values, y_prob_test, CLASS_NAMES)
        save_eval(res, out_path("baselines"), f"{name.replace(' ', '_')}_{split_col}",
                  verbose=False)

    table5 = compare_models(preds_test, CLASS_NAMES)
    table5.to_csv(out_path("tables", f"table5_baselines_{split_col}.csv"))
    print("\n-- Table 5 (test set) --")
    print(table5.round(4).to_string())
    return table5, preds_test, preds_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split_supplier",
                    choices=["split_supplier", "split_time"],
                    help="which split strategy to evaluate baselines on")
    ap.add_argument("--sample", type=int, default=None,
                     help="subsample the TRAINING set to this many rows, for a "
                          "quick smoke test of the pipeline (val/test stay full-size)")
    ap.add_argument("--skip-table1", action="store_true")
    args = ap.parse_args()

    print(f"DATA_DIR={DATA_DIR}  OUT_DIR={OUT_DIR}  SPLIT={args.split}")
    ds = DatasetV2(DATA_DIR, split_col=args.split)

    if not args.skip_table1:
        ds_sup = ds if args.split == "split_supplier" else DatasetV2(DATA_DIR, split_col="split_supplier")
        ds_time = ds if args.split == "split_time" else DatasetV2(DATA_DIR, split_col="split_time")
        run_table1(ds_sup, ds_time)

    table5, _, _ = run_baselines(ds, args.split, sample=args.sample)

    best = table5["Macro_F1"].idxmax()
    print(f"\nBest baseline by Macro F1 ({args.split}): {best} "
          f"({table5.loc[best, 'Macro_F1']:.4f})")
    print("Compare this against the Three-Tower Fusion once it's rebuilt on v2 "
          "(Table 2) -- if a simple model matches or beats it, the complexity of "
          "the three-tower architecture needs stronger justification (per your "
          "professor's note on Table 5).")


if __name__ == "__main__":
    main()
