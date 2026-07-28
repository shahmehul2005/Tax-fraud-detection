"""
model5_attention_fusion.py
==========================
GST Fraud Multiclass Detection -- Model 5
Attention-Based Feature Fusion of MLP + LSTM + GNN Proxy

ARCHITECTURE
------------
This script is a FAST FUSION ONLY script.
It expects the following pre-trained artifacts to already exist in OUT_DIR
(produced by running model1_mlp.py, model3_lstm.py, model4_gnn.py first):

  outputs/model1_mlp.pth                     -- MLP weights
  outputs/model1_mlp_test_probabilities.csv  -- MLP test probabilities
  outputs/model3_lstm.pth                    -- LSTM weights
  outputs/model3_lstm_test_probabilities.csv -- LSTM test probabilities
  outputs/model4_gnn_test_probabilities.csv  -- GNN Proxy test probabilities

Stage 1 -- Load pre-trained tower probabilities
  P_mlp  in R^11  (PyTorch MLP, loaded from CSV)
  P_lstm in R^11  (BiLSTM + Attention, loaded from CSV)
  P_gnn  in R^11  (GNN Proxy XGBoost, loaded from CSV)

Stage 2 -- Attention Fusion (trained here)
  A meta-XGBoost learns which tower to trust per fraud class:
    stack = concat([P_mlp, P_lstm, P_gnn])  -> 33 dims
    fusion_clf.fit(stack_train, y_train)

Run (after running models 1, 3, 4 at least once):
    python model5_attention_fusion.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import xgboost as xgb
import torch
import torch.nn as nn
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, f1_score
)

from shared_preprocessing import (
    load_and_prepare, ALL_FEATURES, TABULAR_FEATURES, CLASS_NAMES, NUM_CLASSES,
)

# ---- Paths ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_LEDGER = os.path.join(BASE_DIR, "data", "raw_gst_ledger.csv")
TRAIN_LABELS = os.path.join(BASE_DIR, "data", "ground_truth_labels.csv")
TEST_LEDGER  = os.path.join(BASE_DIR, "data", "test_raw_gst_ledger.csv")
TEST_LABELS  = os.path.join(BASE_DIR, "data", "test_ground_truth_labels.csv")
OUT_DIR      = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

MLP_PTH       = os.path.join(OUT_DIR, "model1_mlp.pth")
MLP_CSV       = os.path.join(OUT_DIR, "model1_mlp_test_probabilities.csv")
LSTM_PTH      = os.path.join(OUT_DIR, "model3_lstm.pth")
LSTM_CSV      = os.path.join(OUT_DIR, "model3_lstm_test_probabilities.csv")
GNN_CSV       = os.path.join(OUT_DIR, "model4_gnn_test_probabilities.csv")

# Verify all required files exist before proceeding
required = {"MLP weights": MLP_PTH, "MLP probabilities": MLP_CSV,
            "LSTM weights": LSTM_PTH, "LSTM probabilities": LSTM_CSV,
            "GNN probabilities": GNN_CSV}
missing = [name for name, path in required.items() if not os.path.exists(path)]
if missing:
    print("\n[ERROR] Missing pre-trained artifacts:")
    for m in missing:
        print(f"  [X] {m}")
    print("\n  Please run the following scripts first:")
    print("    python model1_mlp.py")
    print("    python model3_lstm.py")
    print("    python model4_gnn.py")
    sys.exit(1)

print("\n" + "="*60)
print("  MODEL 5 -- Attention Fusion (Loading Pre-trained Towers)")
print("="*60)
print("  [OK] All pre-trained artifacts found.\n")


# =============================================================================
# 1. Load Data (needed for y_train, y_test labels and fusion training)
# =============================================================================
print("[1/5] Loading data labels ...")
train_df, le = load_and_prepare(TRAIN_LEDGER, TRAIN_LABELS, build_graph=False)
test_df,  _  = load_and_prepare(TEST_LEDGER,  TEST_LABELS,  build_graph=False)

y_train = train_df["label_encoded"]
y_test  = test_df["label_encoded"]
print(f"  Train samples: {len(y_train)}  |  Test samples: {len(y_test)}")


# =============================================================================
# 2. Load Tower Probabilities from Saved CSVs
# =============================================================================
print("\n[2/5] Loading pre-trained tower probabilities ...")

# -- Tower 1: MLP -------------------------------------------------------------
mlp_df     = pd.read_csv(MLP_CSV)
mlp_cols   = [c for c in mlp_df.columns if c.startswith("MLP_")]
P_mlp_test = mlp_df[mlp_cols].values
acc_mlp    = accuracy_score(y_test, np.argmax(P_mlp_test, axis=1))
print(f"  [OK] MLP  | shape={P_mlp_test.shape} | acc={acc_mlp*100:.2f}%")

# -- Tower 2: LSTM ------------------------------------------------------------
lstm_df      = pd.read_csv(LSTM_CSV)
lstm_cols    = [c for c in lstm_df.columns if c.startswith("LSTM_")]
P_lstm_seq   = lstm_df[lstm_cols].values
ys_te_labels = lstm_df["true_label"].values
acc_lstm     = accuracy_score(ys_te_labels, np.argmax(P_lstm_seq, axis=1))

# Map sequence-level probs back to per-invoice (uniform for unmatched)
n_test = len(y_test)
n_seq  = len(P_lstm_seq)
P_lstm_test = np.ones((n_test, NUM_CLASSES)) / NUM_CLASSES
P_lstm_test[:min(n_test, n_seq)] = P_lstm_seq[:min(n_test, n_seq)]
print(f"  [OK] LSTM | seq_rows={n_seq} -> mapped to {n_test} invoices | seq_acc={acc_lstm*100:.2f}%")

# -- Tower 3: GNN Proxy -------------------------------------------------------
gnn_df     = pd.read_csv(GNN_CSV)
gnn_cols   = [c for c in gnn_df.columns if c.startswith("GNN_")]
P_gnn_test = gnn_df[gnn_cols].values
acc_gnn    = accuracy_score(y_test, np.argmax(P_gnn_test, axis=1))
print(f"  [OK] GNN  | shape={P_gnn_test.shape} | acc={acc_gnn*100:.2f}%")

# Align all to same length
min_len     = min(len(P_mlp_test), len(P_lstm_test), len(P_gnn_test), len(y_test))
P_mlp_test  = P_mlp_test[:min_len]
P_lstm_test = P_lstm_test[:min_len]
P_gnn_test  = P_gnn_test[:min_len]
y_test_arr  = y_test.values[:min_len]


# =============================================================================
# 3. Build Training Stack
# =============================================================================
# We use train probs to FIT the fusion meta-classifier,
# and test probs to EVALUATE it -- no data leakage.
print("\n[3/5] Building fusion stack ...")

MLP_CSV_TRAIN  = os.path.join(OUT_DIR, "model1_mlp_train_probabilities.csv")
GNN_CSV_TRAIN  = os.path.join(OUT_DIR, "model4_gnn_train_probabilities.csv")
LSTM_CSV_TRAIN = os.path.join(OUT_DIR, "model3_lstm_train_probabilities.csv")

def load_train_probs(csv_path, prefix, n_expected, n_classes=NUM_CLASSES):
    if not os.path.exists(csv_path):
        print(f"  [!] {os.path.basename(csv_path)} not found -- re-run the base model first")
        raise FileNotFoundError(f"Missing: {csv_path}")
    df   = pd.read_csv(csv_path)
    cols = [c for c in df.columns if c.startswith(prefix)]
    probs = df[cols].values
    n_loaded = len(probs)
    if n_loaded == n_expected:
        print(f"  [OK] {os.path.basename(csv_path)} -- {n_loaded:,} rows (invoice-level)")
        return probs
    elif n_loaded < n_expected:
        # Sequence-level: pad remaining invoices with uniform prior
        print(f"  [~]  {os.path.basename(csv_path)} -- {n_loaded:,} seq rows -> padded to {n_expected:,} with uniform prior")
        padded = np.ones((n_expected, n_classes)) / n_classes
        padded[:n_loaded] = probs
        return padded
    else:
        print(f"  [OK] {os.path.basename(csv_path)} -- {n_loaded:,} rows, truncated to {n_expected:,}")
        return probs[:n_expected]

n_train = len(y_train)
P_mlp_train  = load_train_probs(MLP_CSV_TRAIN,  "MLP_",  n_train)
P_lstm_train = load_train_probs(LSTM_CSV_TRAIN, "LSTM_", n_train)
P_gnn_train  = load_train_probs(GNN_CSV_TRAIN,  "GNN_",  n_train)

stack_train = np.hstack([P_mlp_train, P_lstm_train, P_gnn_train])
stack_test  = np.hstack([P_mlp_test,  P_lstm_test,  P_gnn_test])

print(f"  Stack dims -- train: {stack_train.shape}  |  test: {stack_test.shape}")


# =============================================================================
# 4. Attention Fusion Layer (Meta-XGBoost)
# =============================================================================
print("\n[4/5] Training Attention Fusion Layer (Meta-XGBoost) ...")

fusion_clf = xgb.XGBClassifier(
    objective="multi:softprob", num_class=NUM_CLASSES,
    n_estimators=300, max_depth=5, learning_rate=0.05,
    subsample=0.9, colsample_bytree=0.9,
    tree_method="hist", eval_metric="mlogloss",
    random_state=42, n_jobs=-1, verbosity=0,
)
sw_fuse = compute_sample_weight("balanced", y_train.values[:min_len])
fusion_clf.fit(
    stack_train[:min_len], y_train.values[:min_len],
    sample_weight=sw_fuse,
    eval_set=[(stack_test, y_test_arr)],
    verbose=False,
)

y_pred_fused = fusion_clf.predict(stack_test)
P_fused      = fusion_clf.predict_proba(stack_test)


# =============================================================================
# 5. Evaluation
# =============================================================================
from sklearn.metrics import precision_score, recall_score

print("\n[5/5] Evaluation Results")
print("="*60)
acc_fused = accuracy_score(y_test_arr, y_pred_fused)
report    = classification_report(
    y_test_arr, y_pred_fused, target_names=le.classes_, digits=4
)

# -- Per-model aggregate metrics ----------------------------------------------
def model_metrics(y_true, y_pred, label):
    return {
        "Model"       : label,
        "Accuracy"    : accuracy_score(y_true, y_pred) * 100,
        "Macro-P"     : precision_score(y_true, y_pred, average="macro",    zero_division=0) * 100,
        "Macro-R"     : recall_score(   y_true, y_pred, average="macro",    zero_division=0) * 100,
        "Macro-F1"    : f1_score(       y_true, y_pred, average="macro",    zero_division=0) * 100,
        "Weighted-P"  : precision_score(y_true, y_pred, average="weighted", zero_division=0) * 100,
        "Weighted-R"  : recall_score(   y_true, y_pred, average="weighted", zero_division=0) * 100,
        "Weighted-F1" : f1_score(       y_true, y_pred, average="weighted", zero_division=0) * 100,
    }

rows = [
    model_metrics(y_test_arr,   np.argmax(P_mlp_test,  axis=1), "MLP"),
    # LSTM: evaluated on sequence-level only (padded rows use uniform prior -> misleading at invoice level)
    model_metrics(ys_te_labels, np.argmax(P_lstm_seq,  axis=1), "LSTM (seq)"),
    model_metrics(y_test_arr,   np.argmax(P_gnn_test,  axis=1), "GNN Proxy"),
    model_metrics(y_test_arr,   y_pred_fused,                   "Fusion"),
]
metrics_df = pd.DataFrame(rows).set_index("Model")

# -- Per-class table for fused model ------------------------------------------
p_pc  = precision_score(y_test_arr, y_pred_fused, average=None, labels=range(NUM_CLASSES), zero_division=0)
r_pc  = recall_score(   y_test_arr, y_pred_fused, average=None, labels=range(NUM_CLASSES), zero_division=0)
f1_pc = f1_score(       y_test_arr, y_pred_fused, average=None, labels=range(NUM_CLASSES), zero_division=0)

per_class_df = pd.DataFrame({
    "Precision" : p_pc,
    "Recall"    : r_pc,
    "F1-Score"  : f1_pc,
}, index=le.classes_)

# -- Console output -----------------------------------------------------------
print(f"\n  Base Tower Accuracies:")
print(f"    MLP  (Tabular)   : {acc_mlp*100:.2f}%")
print(f"    LSTM (Seq-level) : {acc_lstm*100:.2f}%")
print(f"    GNN  (Proxy)     : {acc_gnn*100:.2f}%")
print(f"\n  *** FUSED MODEL ACCURACY : {acc_fused*100:.2f}% ***")

print("\n" + "-"*60)
print("  Fused Model -- Per-Class Metrics")
print("-"*60)
print(f"  {'Class':<25} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10}")
for cls in le.classes_:
    p = per_class_df.loc[cls, "Precision"]
    r = per_class_df.loc[cls, "Recall"]
    f = per_class_df.loc[cls, "F1-Score"]
    print(f"  {cls:<25} {p*100:>9.2f}% {r*100:>9.2f}% {f*100:>9.2f}%")
print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10}")
print(f"  {'Macro Avg':<25} {per_class_df['Precision'].mean()*100:>9.2f}% {per_class_df['Recall'].mean()*100:>9.2f}% {per_class_df['F1-Score'].mean()*100:>9.2f}%")

print("\n" + "-"*60)
print("  Combined Model Comparison (Macro / Weighted)")
print("-"*60)
print(f"  {'Model':<12} {'Acc':>7} {'M-P':>7} {'M-R':>7} {'M-F1':>7} {'W-P':>7} {'W-R':>7} {'W-F1':>7}")
print(f"  {'-'*12} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
for _, row in metrics_df.reset_index().iterrows():
    print(f"  {row['Model']:<12} {row['Accuracy']:>6.2f}% {row['Macro-P']:>6.2f}% {row['Macro-R']:>6.2f}% {row['Macro-F1']:>6.2f}% {row['Weighted-P']:>6.2f}% {row['Weighted-R']:>6.2f}% {row['Weighted-F1']:>6.2f}%")
print()

# Save text report
report_path = os.path.join(OUT_DIR, "model5_fusion_classification_report.txt")
with open(report_path, "w") as f:
    f.write("MODEL 5 -- Attention-Based Feature Fusion (MLP + LSTM + GNN)\n")
    f.write("Multiclass GST Fraud Detection\n")
    f.write("="*60 + "\n\n")
    f.write("Base model accuracies\n")
    f.write(f"  MLP        : {acc_mlp*100:.2f}%\n")
    f.write(f"  LSTM (seq) : {acc_lstm*100:.2f}%\n")
    f.write(f"  GNN Proxy  : {acc_gnn*100:.2f}%\n\n")
    f.write(f"FUSED MODEL ACCURACY: {acc_fused*100:.2f}%\n\n")
    f.write("-"*60 + "\n")
    f.write("Fused Model -- Per-Class Metrics\n")
    f.write("-"*60 + "\n")
    f.write(f"{'Class':<25} {'Precision':>11} {'Recall':>11} {'F1-Score':>11}\n")
    for cls in le.classes_:
        p = per_class_df.loc[cls, "Precision"]
        r = per_class_df.loc[cls, "Recall"]
        fv = per_class_df.loc[cls, "F1-Score"]
        f.write(f"{cls:<25} {p*100:>10.2f}% {r*100:>10.2f}% {fv*100:>10.2f}%\n")
    f.write(f"{'Macro Avg':<25} {per_class_df['Precision'].mean()*100:>10.2f}% {per_class_df['Recall'].mean()*100:>10.2f}% {per_class_df['F1-Score'].mean()*100:>10.2f}%\n")
    f.write("\n" + "-"*60 + "\n")
    f.write("Combined Model Comparison\n")
    f.write("-"*60 + "\n")
    f.write(metrics_df.to_string(float_format=lambda x: f"{x:.2f}%"))
    f.write("\n\n")
    f.write("Full Classification Report (Fusion)\n")
    f.write("-"*60 + "\n")
    f.write(report)
print(f"  Report saved -> {report_path}")

# -- Confusion Matrix ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 12))
cm   = confusion_matrix(y_test_arr, y_pred_fused, normalize='true')
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(ax=ax, colorbar=True, xticks_rotation=45, cmap="YlOrRd", values_format=".1%")
for text in disp.text_.ravel():
    text.set_fontsize(12)
    text.set_weight('bold')
ax.set_title("Model 5 - Attention Fusion Confusion Matrix\n(Multiclass GST Fraud)", fontsize=14)
plt.tight_layout()
cm_path = os.path.join(OUT_DIR, "model5_fusion_confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"  Confusion matrix saved -> {cm_path}")

# -- Model Comparison Bar Chart -----------------------------------------------
model_names = ["MLP\n(Tabular)", "LSTM\n(Temporal)", "GNN Proxy\n(Topology)", "Fusion\n(Attention)"]
accuracies  = [acc_mlp*100, acc_lstm*100, acc_gnn*100, acc_fused*100]
colors      = ["steelblue", "forestgreen", "darkorange", "crimson"]

fig2, ax2 = plt.subplots(figsize=(10, 6))
bars = ax2.bar(model_names, accuracies, color=colors, width=0.5, edgecolor="black")
for bar, v in zip(bars, accuracies):
    ax2.text(bar.get_x() + bar.get_width()/2, v + 0.3, f"{v:.2f}%",
             ha="center", va="bottom", fontsize=11, fontweight="bold")
ax2.set_ylim(0, 105)
ax2.set_ylabel("Accuracy (%)", fontsize=12)
ax2.set_title("GST Fraud Detection -- Multiclass Accuracy Comparison\n(MLP + LSTM + GNN -> Fusion)", fontsize=13)
ax2.axhline(90, color="gray", linestyle="--", linewidth=1, alpha=0.6, label="90% target")
ax2.legend(fontsize=10)
plt.tight_layout()
comp_path = os.path.join(OUT_DIR, "model_comparison_accuracy.png")
plt.savefig(comp_path, dpi=150)
plt.close()
print(f"  Comparison chart saved -> {comp_path}")

# -- Per-class F1 Heatmap -----------------------------------------------------
f1_matrix = {}
f1_matrix["MLP"]      = f1_score(y_test_arr, np.argmax(P_mlp_test,  axis=1), average=None, labels=range(NUM_CLASSES))
f1_matrix["LSTM"]     = f1_score(y_test_arr, np.argmax(P_lstm_test, axis=1), average=None, labels=range(NUM_CLASSES))
f1_matrix["GNN_Prox"] = f1_score(y_test_arr, np.argmax(P_gnn_test,  axis=1), average=None, labels=range(NUM_CLASSES))
f1_matrix["Fusion"]   = f1_score(y_test_arr, y_pred_fused,           average=None, labels=range(NUM_CLASSES))

f1_df = pd.DataFrame(f1_matrix, index=le.classes_)

fig3, ax3 = plt.subplots(figsize=(10, 9))
sns.heatmap(f1_df, annot=True, fmt=".2f", cmap="RdYlGn",
            vmin=0, vmax=1, ax=ax3, linewidths=0.5)
ax3.set_title("Per-Class F1-Score Heatmap\n(MLP, LSTM, GNN vs Fusion)", fontsize=13)
ax3.set_ylabel("Fraud Class")
ax3.set_xlabel("Model")
plt.tight_layout()
hm_path = os.path.join(OUT_DIR, "f1_heatmap_all_models.png")
plt.savefig(hm_path, dpi=150)
plt.close()
print(f"  F1 heatmap saved -> {hm_path}")

print("\n  [DONE] Model 5 (Fusion) complete.")
print(f"\n  Final Fused Model Accuracy: {acc_fused*100:.2f}%")
print("\n  All outputs saved to:", OUT_DIR)
