"""
run_temporal_split.py
======================
Collects and formats Tables 6 & 7 from the already-run temporal-split and
supplier-disjoint outputs (no retraining, runs in a couple of seconds).

Outputs written to outputs/tables/:
  * table6_temporal_per_class.csv            -- per-class P/R/F1/PR-AUC on split_time (all models)
  * table6_random_vs_temporal.csv            -- PDF Table 6: Random vs Temporal overall comparison
  * table7_per_class_temporal_degradation.csv-- PDF Table 7: Fusion per-class Random vs Temporal ΔF1 & PR-AUC
  * table7_cross_split_comparison.csv        -- long-form cross-split summary (+ binary Fraud P/R)
  * table7_cross_split_pivot.csv             -- pivoted cross-split summary
"""
import os
import pandas as pd
import numpy as np

from config import CLASS_NAMES, out_path
from evaluation import evaluate, save_eval, binary_from_multiclass


def load_probabilities(tag, part, split_col="split_time"):
    """Load a tower's saved probability CSV for a given split/part."""
    fname_map = {
        "RULE": f"rule_based_{split_col}_{part}_probabilities.csv",
        "MLP":  f"model1_mlp_v2_{split_col}_{part}_probabilities.csv",
        "LSTM": f"model3_lstm_v2_{split_col}_{part}_probabilities.csv",
        "GNN":  f"model4_gnn_v2_{split_col}_{part}_probabilities.csv",
        "FUSION": f"fusion_{split_col}_{part}_probabilities.csv",
    }
    path = out_path("probabilities", fname_map[tag])
    if not os.path.exists(path):
        return None, path
    return pd.read_csv(path), path


def check_prerequisites():
    """Check whether required tower probabilities and fusion tables exist."""
    missing = []
    for tag in ["RULE", "MLP", "LSTM", "GNN"]:
        for part in ["train", "val", "test"]:
            df, path = load_probabilities(tag, part, "split_time")
            if df is None:
                missing.append(path)
    fusion_tbl = out_path("tables", "fusion_split_time_per_class_metrics.csv")
    if not os.path.exists(fusion_tbl):
        missing.append(fusion_tbl)
    return missing


def get_prefix(tag):
    return {"RULE": "RULE_", "MLP": "MLP_", "LSTM": "LSTM_",
            "GNN": "GNN_", "FUSION": "FUSION_"}[tag]


def probs_from_csv(df, tag):
    prefix = get_prefix(tag)
    cols = [f"{prefix}{c}" for c in CLASS_NAMES]
    return df[cols].values.astype(np.float32)


def _eval_tag(tag, split_col):
    """Return (overall_dict, per_class_df, binary_fraud_prec, binary_fraud_rec) or None."""
    if tag == "FUSION":
        ov_path = out_path("tables", f"fusion_{split_col}_overall_metrics.csv")
        pc_path = out_path("tables", f"fusion_{split_col}_per_class_metrics.csv")
        bin_path = out_path("tables", f"fusion_binary_{split_col}_per_class_metrics.csv")
        if not (os.path.exists(ov_path) and os.path.exists(pc_path)):
            return None
        ov = pd.read_csv(ov_path).iloc[0].to_dict()
        pc = pd.read_csv(pc_path).set_index("Class")
        prec = rec = np.nan
        if os.path.exists(bin_path):
            bdf = pd.read_csv(bin_path).set_index("Class")
            if "Fraud" in bdf.index:
                prec = float(bdf.loc["Fraud", "Precision"])
                rec = float(bdf.loc["Fraud", "Recall"])
        return ov, pc, prec, rec

    df, _ = load_probabilities(tag, "test", split_col)
    if df is None:
        return None
    y_true = df["true_label"].values.astype(int)
    prob = probs_from_csv(df, tag)
    res = evaluate(y_true, prob, CLASS_NAMES)
    yb, pb, yb_pred = binary_from_multiclass(y_true, prob, normal_idx=0)
    res_bin = evaluate(yb, pb, ["Normal", "Fraud"], y_pred_override=yb_pred)
    prec = float(res_bin.per_class.loc["Fraud", "Precision"])
    rec = float(res_bin.per_class.loc["Fraud", "Recall"])
    return res.overall, res.per_class, prec, rec


# ══════════════════════════════════════════════════════════════════════ Table 6

def build_temporal_per_class(split_col="split_time"):
    """Per-class P/R/F1/PR-AUC on the temporal test set for all models."""
    rows = []
    for tag in ["RULE", "GNN", "MLP", "LSTM", "FUSION"]:
        out = _eval_tag(tag, split_col)
        if out is None:
            print(f"  [SKIP] {tag}: outputs not found for {split_col}")
            continue
        ov, pc, _, _ = out
        if tag != "FUSION":
            # Also save individual eval CSVs cleanly for non-fusion towers
            df, _ = load_probabilities(tag, "test", split_col)
            res = evaluate(df["true_label"].values.astype(int), probs_from_csv(df, tag), CLASS_NAMES)
            save_eval(res, out_path("tables"), f"table6_temporal_{tag.lower()}", verbose=False)
        for cls_name, r in pc.iterrows():
            rows.append({
                "Model": tag,
                "Class": cls_name,
                "Precision": float(r["Precision"]),
                "Recall": float(r["Recall"]),
                "F1": float(r["F1-Score"]),
                "PR-AUC": float(r["PR-AUC"]),
                "Support": int(r["Support"]),
            })
        print(f"  {tag:6s}: Acc={ov['Accuracy']:.4f}  BalAcc={ov['Balanced_Accuracy']:.4f}  "
              f"MacroF1={ov['Macro_F1']:.4f}  WeightedF1={ov['Weighted_F1']:.4f}  "
              f"MacroPR-AUC={ov['Macro_PR_AUC']:.4f}")

    t6 = pd.DataFrame(rows)
    t6.to_csv(out_path("tables", "table6_temporal_per_class.csv"), index=False)
    return t6


# ══════════════════════════════════════════════════════════════════════ Cross-split (PDF Tables 6 & 7)

def build_cross_split_tables(split_col_time="split_time", split_col_sup="split_supplier"):
    """
    Produces:
      1. PDF Table 6 (table6_random_vs_temporal.csv):
         Accuracy, Balanced Accuracy, Macro F1, Weighted F1, Macro PR-AUC
         for Random (supplier-disjoint) vs Temporal splits.
      2. PDF Table 7 (table7_per_class_temporal_degradation.csv):
         Per-fraud-class Random F1, Temporal F1, dF1, Random PR-AUC, Temporal PR-AUC
         for Three-Tower Fusion.
      3. Summary + Pivot CSVs (table7_cross_split_comparison.csv / pivot).
    """
    summary_rows, pdf_t6_rows = [], []

    # Optional: include XGBoost baseline if table5 CSV exists for random (and temporal if ever run)
    t5_sup_path = out_path("tables", "table5_baselines_split_supplier.csv")
    if os.path.exists(t5_sup_path):
        t5 = pd.read_csv(t5_sup_path).set_index("Model")
        if "XGBoost" in t5.index:
            r = t5.loc["XGBoost"]
            pdf_t6_rows.append({
                "Model": "XGBoost (Tabular Baseline)",
                "Split": "Random (Supplier-Disjoint)",
                "Accuracy": round(float(r["Accuracy"]), 4),
                "Balanced_Accuracy": round(float(r["Balanced_Accuracy"]), 4),
                "Macro_F1": round(float(r["Macro_F1"]), 4),
                "Weighted_F1": round(float(r["Weighted_F1"]), 4),
                "Macro_PR_AUC": round(float(r["Macro_PR_AUC"]), 4),
            })
    t5_time_path = out_path("tables", "table5_baselines_split_time.csv")
    if os.path.exists(t5_time_path):
        t5t = pd.read_csv(t5_time_path).set_index("Model")
        if "XGBoost" in t5t.index:
            r = t5t.loc["XGBoost"]
            pdf_t6_rows.append({
                "Model": "XGBoost (Tabular Baseline)",
                "Split": "Temporal",
                "Accuracy": round(float(r["Accuracy"]), 4),
                "Balanced_Accuracy": round(float(r["Balanced_Accuracy"]), 4),
                "Macro_F1": round(float(r["Macro_F1"]), 4),
                "Weighted_F1": round(float(r["Weighted_F1"]), 4),
                "Macro_PR_AUC": round(float(r["Macro_PR_AUC"]), 4),
            })

    for tag in ["RULE", "MLP", "LSTM", "GNN", "FUSION"]:
        for split_col, label in [
            (split_col_sup,  "Random (Supplier-Disjoint)"),
            (split_col_time, "Temporal"),
        ]:
            out = _eval_tag(tag, split_col)
            if out is None:
                print(f"  [SKIP] {tag}/{label}")
                continue
            ov, _, prec, rec = out
            pdf_t6_rows.append({
                "Model": tag,
                "Split": label,
                "Accuracy": round(float(ov["Accuracy"]), 4),
                "Balanced_Accuracy": round(float(ov["Balanced_Accuracy"]), 4),
                "Macro_F1": round(float(ov["Macro_F1"]), 4),
                "Weighted_F1": round(float(ov["Weighted_F1"]), 4),
                "Macro_PR_AUC": round(float(ov["Macro_PR_AUC"]), 4),
            })
            summary_rows.append({
                "Model": tag,
                "Split": "Temporal" if split_col == split_col_time else "Supplier-Disjoint",
                "Macro_F1": round(float(ov["Macro_F1"]), 4),
                "Balanced_Acc": round(float(ov["Balanced_Accuracy"]), 4),
                "Accuracy": round(float(ov["Accuracy"]), 4),
                "Macro_PR_AUC": round(float(ov["Macro_PR_AUC"]), 4),
                "Binary_Fraud_Precision": round(prec, 4),
                "Binary_Fraud_Recall": round(rec, 4),
            })

    pdf_t6 = pd.DataFrame(pdf_t6_rows)
    pdf_t6.to_csv(out_path("tables", "table6_random_vs_temporal.csv"), index=False)

    t7 = pd.DataFrame(summary_rows)
    t7_pivot = t7.pivot_table(
        index="Model",
        columns="Split",
        values=["Macro_F1", "Balanced_Acc", "Accuracy", "Macro_PR_AUC",
                "Binary_Fraud_Precision", "Binary_Fraud_Recall"],
    )
    t7.to_csv(out_path("tables", "table7_cross_split_comparison.csv"), index=False)
    t7_pivot.to_csv(out_path("tables", "table7_cross_split_pivot.csv"))

    # PDF Table 7: Per-Class Temporal Degradation for Fusion
    sup_out = _eval_tag("FUSION", split_col_sup)
    tim_out = _eval_tag("FUSION", split_col_time)
    deg_rows = []
    if sup_out is not None and tim_out is not None:
        _, pc_sup, _, _ = sup_out
        _, pc_tim, _, _ = tim_out
        for cls in CLASS_NAMES:
            rf1 = float(pc_sup.loc[cls, "F1-Score"])
            tf1 = float(pc_tim.loc[cls, "F1-Score"])
            rpra = float(pc_sup.loc[cls, "PR-AUC"])
            tpra = float(pc_tim.loc[cls, "PR-AUC"])
            deg_rows.append({
                "Class": cls,
                "Random_F1": round(rf1, 4),
                "Temporal_F1": round(tf1, 4),
                "Delta_F1": round(tf1 - rf1, 4),
                "Random_PR_AUC": round(rpra, 4),
                "Temporal_PR_AUC": round(tpra, 4),
            })
        fraud_only = [r for r in deg_rows if r["Class"] != "Normal"]
        deg_rows.append({
            "Class": "Macro_Average_All_11",
            "Random_F1": round(float(np.mean([r["Random_F1"] for r in deg_rows])), 4),
            "Temporal_F1": round(float(np.mean([r["Temporal_F1"] for r in deg_rows])), 4),
            "Delta_F1": round(float(np.mean([r["Delta_F1"] for r in deg_rows])), 4),
            "Random_PR_AUC": round(float(np.mean([r["Random_PR_AUC"] for r in deg_rows])), 4),
            "Temporal_PR_AUC": round(float(np.mean([r["Temporal_PR_AUC"] for r in deg_rows])), 4),
        })
        deg_rows.append({
            "Class": "Macro_Average_Frauds_10",
            "Random_F1": round(float(np.mean([r["Random_F1"] for r in fraud_only])), 4),
            "Temporal_F1": round(float(np.mean([r["Temporal_F1"] for r in fraud_only])), 4),
            "Delta_F1": round(float(np.mean([r["Delta_F1"] for r in fraud_only])), 4),
            "Random_PR_AUC": round(float(np.mean([r["Random_PR_AUC"] for r in fraud_only])), 4),
            "Temporal_PR_AUC": round(float(np.mean([r["Temporal_PR_AUC"] for r in fraud_only])), 4),
        })
    deg_df = pd.DataFrame(deg_rows)
    deg_df.to_csv(out_path("tables", "table7_per_class_temporal_degradation.csv"), index=False)

    return pdf_t6, t7, deg_df


def main():
    print("\n" + "=" * 70)
    print("  Tables 6 & 7 — Temporal Split Evaluation")
    print("=" * 70)

    missing = check_prerequisites()
    if missing:
        print("\n[WARNING] Missing files:")
        for m in missing:
            print(f"  {m}")
        print()

    print("\n--- TEMPORAL TEST SET: Per-Model Overall & Per-Class ---")
    t6_pc = build_temporal_per_class()
    if not t6_pc.empty:
        print("\nPer-Class F1 on Temporal Test Set:")
        pivot = t6_pc.pivot_table(index="Class", columns="Model", values="F1").reindex(CLASS_NAMES).round(4)
        print(pivot[["RULE", "MLP", "LSTM", "GNN", "FUSION"] if all(c in pivot.columns for c in ["RULE","MLP","LSTM","GNN","FUSION"]) else pivot.columns].to_string())

    print("\n--- PDF TABLE 6: Random (Supplier-Disjoint) vs Temporal Comparison ---")
    pdf_t6, t7, deg_df = build_cross_split_tables()
    if not pdf_t6.empty:
        print(pdf_t6.to_string(index=False))

    print("\n--- PDF TABLE 7: Per-Class Temporal Degradation (Fusion) ---")
    if not deg_df.empty:
        print(deg_df.to_string(index=False))

    print("\n  Tables 6 & 7 complete.\n")


if __name__ == "__main__":
    main()
