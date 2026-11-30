"""
evaluation.py
=============
ONE place that computes every metric the professor's tables ask for, from
y_true + predicted probabilities. Every tower / baseline / fusion script
should save its predictions and call into this file -- never recompute
metrics ad hoc, so every table in the report is produced the same way.

Core object: EvalResult, returned by evaluate().
    .overall      -> dict for Table 2 (one row: accuracy, balanced_accuracy,
                      macro/weighted P/R/F1, macro PR-AUC)
    .per_class    -> DataFrame for Table 3 (precision/recall/F1/PR-AUC/support
                      per class)
    .confusion    -> confusion matrix (DataFrame, labelled)

Usage
-----
    from evaluation import evaluate, save_eval, compare_models

    res = evaluate(y_true, y_prob, class_names)
    save_eval(res, out_dir, "fusion_test")          # writes CSV + prints

    # Table 2 style multi-model comparison:
    table2 = compare_models({
        "Tabular MLP Tower": (y_true, y_prob_mlp),
        "Temporal BiLSTM Tower": (y_true, y_prob_lstm),
        "Structural/Graph Tower": (y_true, y_prob_gnn),
        "Three-Tower Score Fusion": (y_true, y_prob_fusion),
    }, class_names)
"""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    average_precision_score, confusion_matrix, roc_auc_score,
)


@dataclass
class EvalResult:
    overall: dict
    per_class: pd.DataFrame
    confusion: pd.DataFrame
    class_names: list


def _one_hot(y_true, n_classes):
    oh = np.zeros((len(y_true), n_classes))
    oh[np.arange(len(y_true)), y_true] = 1
    return oh


def evaluate(y_true, y_prob, class_names, y_pred_override=None) -> EvalResult:
    """
    y_true  : array-like of int class indices, shape (n,)
    y_prob  : array-like of shape (n, n_classes) -- predicted probabilities
              (each row should sum to ~1; argmax is used for hard predictions)
    class_names : list[str], length n_classes, in the same index order as y_prob
    y_pred_override : optional hard predictions (n,) to use for accuracy /
              precision / recall / F1 / confusion matrix INSTEAD of
              y_prob.argmax(axis=1). y_prob is still used for PR-AUC (ranking).
              Default None = unchanged behavior for every existing caller.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    n_classes = len(class_names)
    assert y_prob.shape[1] == n_classes, \
        f"y_prob has {y_prob.shape[1]} columns but {n_classes} class names given"
    y_pred = (y_prob.argmax(axis=1) if y_pred_override is None
              else np.asarray(y_pred_override).astype(int))
    y_oh = _one_hot(y_true, n_classes)

    # ---- per-class precision/recall/F1/support -------------------------------
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(n_classes), zero_division=0)

    # ---- per-class one-vs-rest PR-AUC -----------------------------------------
    pr_auc = np.full(n_classes, np.nan)
    for c in range(n_classes):
        if y_oh[:, c].sum() > 0 and y_oh[:, c].sum() < len(y_oh):
            pr_auc[c] = average_precision_score(y_oh[:, c], y_prob[:, c])

    per_class = pd.DataFrame({
        "Class": class_names, "Precision": prec, "Recall": rec,
        "F1-Score": f1, "PR-AUC": pr_auc, "Support": support,
    }).set_index("Class")

    # ---- overall / macro / weighted -------------------------------------------
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(n_classes), average="macro", zero_division=0)
    wp, wr, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(n_classes), average="weighted", zero_division=0)
    macro_pr_auc = np.nanmean(pr_auc)

    overall = {
        "Accuracy": acc, "Balanced_Accuracy": bal_acc,
        "Macro_Precision": mp, "Macro_Recall": mr, "Macro_F1": mf1,
        "Weighted_Precision": wp, "Weighted_Recall": wr, "Weighted_F1": wf1,
        "Macro_PR_AUC": macro_pr_auc,
    }

    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)

    return EvalResult(overall=overall, per_class=per_class, confusion=cm_df,
                       class_names=class_names)


def binary_from_multiclass(y_true, y_prob, normal_idx=0):
    """Collapse multiclass truth/predictions to binary Normal-vs-Fraud.

    Returns (y_true_bin, y_prob_bin, y_pred_bin_hard):
      y_true_bin       -- 1 if the true class is any fraud class
      y_prob_bin       -- [1-s, s] with s = 1 - P(Normal): a CONTINUOUS ranking
                          score, meant for PR-AUC only
      y_pred_bin_hard  -- 1 if the 11-way ARGMAX prediction is any non-Normal
                          class. This is what accuracy/precision/recall/F1
                          must be computed from (pass it to evaluate() as
                          y_pred_override), matching the v1 report's
                          convention ("mapping any non-Normal prediction to
                          Fraud") and keeping the binary table consistent
                          with the multiclass one.

    Why not just argmax y_prob_bin: with 10 fraud classes vs 1 Normal, the
    11-way argmax can correctly pick Normal as the single largest class
    (e.g. 0.15) while the fraud classes together hold 0.85; thresholding
    1-P(Normal) at 0.5 would then flip that row to Fraud and make the binary
    Normal recall disagree with the multiclass Normal recall.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_true_bin = (y_true != normal_idx).astype(int)
    p_fraud = 1.0 - y_prob[:, normal_idx]
    y_prob_bin = np.stack([1 - p_fraud, p_fraud], axis=1)
    y_pred_bin_hard = (y_prob.argmax(axis=1) != normal_idx).astype(int)
    return y_true_bin, y_prob_bin, y_pred_bin_hard


def save_eval(res: EvalResult, out_dir: str, tag: str, verbose: bool = True):
    os.makedirs(out_dir, exist_ok=True)
    overall_df = pd.DataFrame([res.overall])
    overall_df.to_csv(os.path.join(out_dir, f"{tag}_overall_metrics.csv"), index=False)
    res.per_class.to_csv(os.path.join(out_dir, f"{tag}_per_class_metrics.csv"))
    res.confusion.to_csv(os.path.join(out_dir, f"{tag}_confusion_matrix.csv"))
    if verbose:
        print(f"\n=== {tag} ===")
        print(f"Accuracy: {res.overall['Accuracy']*100:.2f}%  "
              f"Balanced Acc: {res.overall['Balanced_Accuracy']*100:.2f}%  "
              f"Macro F1: {res.overall['Macro_F1']*100:.2f}%  "
              f"Weighted F1: {res.overall['Weighted_F1']*100:.2f}%  "
              f"Macro PR-AUC: {res.overall['Macro_PR_AUC']:.4f}")
        print(res.per_class.round(4).to_string())
    return overall_df, res.per_class


def compare_models(preds: dict, class_names, out_dir: str = None) -> pd.DataFrame:
    """
    preds: {model_name: (y_true, y_prob)}  -- y_true should be identical
           across models (same test set); kept per-model for safety.
    Returns Table-2-style DataFrame: one row per model, all overall metrics.
    """
    rows = []
    for name, (y_true, y_prob) in preds.items():
        res = evaluate(y_true, y_prob, class_names)
        row = {"Model": name, "Accuracy": res.overall["Accuracy"],
               "Balanced_Accuracy": res.overall["Balanced_Accuracy"],
               "Macro_Precision": res.overall["Macro_Precision"],
               "Macro_Recall": res.overall["Macro_Recall"],
               "Macro_F1": res.overall["Macro_F1"],
               "Weighted_F1": res.overall["Weighted_F1"],
               "Macro_PR_AUC": res.overall["Macro_PR_AUC"]}
        rows.append(row)
    table = pd.DataFrame(rows).set_index("Model")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        table.to_csv(os.path.join(out_dir, "table2_model_comparison.csv"))
    return table


# ═══════════════════════════════════════════════════════════════════════ self-test
def _self_test():
    """Sanity-checks the harness against known-answer synthetic predictions
    BEFORE any real tower exists -- run this file directly to verify."""
    rng = np.random.default_rng(0)
    class_names = ["Normal", "FraudA", "FraudB"]
    n = 3000
    y_true = rng.choice(3, size=n, p=[0.8, 0.1, 0.1])

    # Case 1: a "perfect" model -> expect accuracy == 1.0 everywhere
    y_prob_perfect = _one_hot(y_true, 3) * 0.98 + 0.01
    r = evaluate(y_true, y_prob_perfect, class_names)
    assert abs(r.overall["Accuracy"] - 1.0) < 1e-9, "perfect model should score 100%"
    assert abs(r.overall["Macro_F1"] - 1.0) < 1e-9
    assert r.per_class.loc["FraudA", "Recall"] == 1.0
    print("[OK] perfect-model case: accuracy=1.0, macro F1=1.0")

    # Case 2: a model that ALWAYS predicts Normal -> recall 0 for both frauds,
    # but overall accuracy should equal the Normal class's prevalence (~0.8)
    y_prob_lazy = np.tile([0.98, 0.01, 0.01], (n, 1))
    r2 = evaluate(y_true, y_prob_lazy, class_names)
    assert abs(r2.overall["Accuracy"] - (y_true == 0).mean()) < 1e-9
    assert r2.per_class.loc["FraudA", "Recall"] == 0.0
    assert r2.per_class.loc["FraudB", "Recall"] == 0.0
    # balanced accuracy must be much lower than accuracy here -- this is the
    # whole point of reporting it alongside accuracy on an imbalanced dataset
    assert r2.overall["Balanced_Accuracy"] < r2.overall["Accuracy"] - 0.3
    print(f"[OK] always-Normal case: accuracy={r2.overall['Accuracy']:.3f} "
          f"(~= Normal prevalence) but balanced accuracy={r2.overall['Balanced_Accuracy']:.3f}")

    # Case 3: a uniform-random model -> macro PR-AUC should sit near each
    # class's own prevalence (chance level for PR-AUC, NOT near 0.5 like ROC-AUC)
    y_prob_rand = rng.dirichlet(np.ones(3), size=n)
    r3 = evaluate(y_true, y_prob_rand, class_names)
    prevalence = pd.Series(y_true).value_counts(normalize=True).sort_index()
    for i, c in enumerate(class_names):
        chance = prevalence.get(i, 0)
        assert abs(r3.per_class.loc[c, "PR-AUC"] - chance) < 0.05, \
            f"{c}: PR-AUC {r3.per_class.loc[c,'PR-AUC']:.3f} should be near chance {chance:.3f}"
    print("[OK] random-model case: each class's PR-AUC sits near its own prevalence (chance level)")

    # Case 4: binary collapse -- must be CONSISTENT with the multiclass result
    yb, pb, yb_pred = binary_from_multiclass(y_true, y_prob_perfect, normal_idx=0)
    rb = evaluate(yb, pb, ["Normal", "Fraud"], y_pred_override=yb_pred)
    assert abs(rb.overall["Accuracy"] - 1.0) < 1e-9
    print("[OK] binary_from_multiclass collapse works on the perfect-model case")

    # Case 4b: the exact failure seen in the real fusion run -- argmax picks
    # Normal (0.15 is the largest single class) but P(Normal) < 0.5. Binary
    # Normal recall must equal multiclass Normal recall, not collapse to 0.
    diffuse = np.tile([0.15] + [0.085] * 10, (200, 1))
    y_diffuse = np.zeros(200, dtype=int)
    r_mc = evaluate(y_diffuse, diffuse, ["Normal"] + [f"F{i}" for i in range(10)])
    yb2, pb2, yp2 = binary_from_multiclass(y_diffuse, diffuse, normal_idx=0)
    r_bin = evaluate(yb2, pb2, ["Normal", "Fraud"], y_pred_override=yp2)
    assert r_mc.per_class.loc["Normal", "Recall"] == 1.0
    assert r_bin.per_class.loc["Normal", "Recall"] == 1.0, "binary/multiclass Normal recall disagree"
    print("[OK] diffuse-Normal case: binary Normal recall matches multiclass (1.0 == 1.0)")

    # Case 5: compare_models table has the right shape / columns
    table = compare_models({
        "Perfect": (y_true, y_prob_perfect),
        "Lazy": (y_true, y_prob_lazy),
        "Random": (y_true, y_prob_rand),
    }, class_names)
    assert list(table.index) == ["Perfect", "Lazy", "Random"]
    assert table.loc["Perfect", "Accuracy"] > table.loc["Random", "Accuracy"]
    print("[OK] compare_models table:")
    print(table.round(4).to_string())

    print("\nAll self-tests passed.")


if __name__ == "__main__":
    _self_test()
