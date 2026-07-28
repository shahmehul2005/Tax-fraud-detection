"""
model1_xgboost.py
=================
GST Fraud Multiclass Detection — Model 1
Graph-Augmented XGBoost with Positive-Unlabeled (PU) Learning

Key design decisions
--------------------
* Multiclass target: 11 classes (Normal + 10 fraud typologies)
* Graph topology features (PageRank, degree centrality) expose circular
  trading and hub-and-spoke networks that tabular features miss.
* PU learning: class_weight parameter compensates for the fact that
  label=0 (Normal) may contain unlabelled frauds captured after training.
* Tree method: 'hist' (CPU-friendly, GPU-ready via tree_method='gpu_hist')

Run
---
    python model1_xgboost.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.utils.class_weight import compute_sample_weight

from shared_preprocessing import (
    load_and_prepare, get_X_y, scale_features, CLASS_NAMES, NUM_CLASSES,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
TRAIN_LEDGER  = "/mnt/user-data/uploads/raw_gst_ledger.csv"
TRAIN_LABELS  = "/mnt/user-data/uploads/ground_truth_labels.csv"
TEST_LEDGER   = "/mnt/user-data/uploads/test_raw_gst_ledger.csv"
TEST_LABELS   = "/mnt/user-data/uploads/test_ground_truth_labels.csv"
OUT_DIR       = "/mnt/user-data/outputs"
os.makedirs(OUT_DIR, exist_ok=True)


# ── 1. Load Data ──────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  MODEL 1 — Graph-Augmented XGBoost (PU Learning)")
print("="*60)

print("\n[1/5] Loading training data …")
train_df, le = load_and_prepare(TRAIN_LEDGER, TRAIN_LABELS, build_graph=True)

print("[1/5] Loading test data …")
test_df, _   = load_and_prepare(TEST_LEDGER, TEST_LABELS, build_graph=True)


# ── 2. Features & Split ───────────────────────────────────────────────────────
print("\n[2/5] Preparing features …")
X_train_raw, y_train = get_X_y(train_df, use_graph=True)
X_test_raw,  y_test  = get_X_y(test_df,  use_graph=True)

X_train, X_test, scaler = scale_features(X_train_raw, X_test_raw)

print(f"  Train : {X_train.shape}  |  Test : {X_test.shape}")
print(f"  Classes ({NUM_CLASSES}): {CLASS_NAMES}")


# ── 3. PU-Learning class weights ──────────────────────────────────────────────
print("\n[3/5] Computing PU-Learning sample weights …")
# Penalise known frauds (labels 0..9 that are NOT 'Normal') more heavily,
# because label=Normal may silently contain uncaught frauds.
sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
# Additionally boost the fraud classes by 2x to compensate for PU noise
fraud_mask = y_train != le.transform(["Normal"])[0]
sample_weights[fraud_mask] *= 2.0
print(f"  Mean sample weight (Normal): {sample_weights[~fraud_mask].mean():.3f}")
print(f"  Mean sample weight (Fraud) : {sample_weights[fraud_mask].mean():.3f}")


# ── 4. Train XGBoost ──────────────────────────────────────────────────────────
print("\n[4/5] Training XGBoost (multiclass) …")
clf = xgb.XGBClassifier(
    objective        = "multi:softprob",
    num_class        = NUM_CLASSES,
    n_estimators     = 500,
    max_depth        = 8,
    learning_rate    = 0.05,
    subsample        = 0.85,
    colsample_bytree = 0.85,
    min_child_weight = 5,
    gamma            = 0.1,
    tree_method      = "hist",
    eval_metric      = "mlogloss",
    random_state     = 42,
    n_jobs           = -1,
    verbosity        = 0,
)

clf.fit(
    X_train, y_train,
    sample_weight       = sample_weights,
    eval_set            = [(X_test, y_test)],
    verbose             = 100,
)

y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)


# ── 5. Evaluation ─────────────────────────────────────────────────────────────
print("\n[5/5] Evaluation Results")
print("="*60)
acc = accuracy_score(y_test, y_pred)
print(f"\n  Overall Accuracy: {acc*100:.2f}%\n")

report = classification_report(
    y_test, y_pred,
    target_names=le.classes_,
    digits=4,
)
print(report)

# Save text report
report_path = os.path.join(OUT_DIR, "model1_xgboost_classification_report.txt")
with open(report_path, "w") as f:
    f.write("MODEL 1 — Graph-Augmented XGBoost (PU Learning)\n")
    f.write("Multiclass GST Fraud Detection\n")
    f.write("="*60 + "\n\n")
    f.write(f"Overall Accuracy: {acc*100:.2f}%\n\n")
    f.write(report)
print(f"\n  Report saved → {report_path}")


# ── 6. Confusion Matrix ───────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 12))
cm = confusion_matrix(y_test, y_pred, normalize='true')
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(ax=ax, colorbar=True, xticks_rotation=45, cmap="Blues", values_format=".1%")
for text in disp.text_.ravel():
    text.set_fontsize(12)
    text.set_weight('bold')
ax.set_title("Model 1 — XGBoost Confusion Matrix\n(Multiclass GST Fraud)", fontsize=14)
plt.tight_layout()
cm_path = os.path.join(OUT_DIR, "model1_xgboost_confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"  Confusion matrix saved → {cm_path}")


# ── 7. SHAP Feature Importance ────────────────────────────────────────────────
print("\n  Generating SHAP feature importance …")
explainer   = shap.TreeExplainer(clf)
shap_sample = X_test.iloc[:3000]
shap_values = explainer.shap_values(shap_sample)

# Mean absolute SHAP across all classes
mean_shap = np.abs(np.array(shap_values)).mean(axis=0).mean(axis=0)
feat_imp  = pd.Series(mean_shap, index=X_test.columns).sort_values(ascending=False)

fig2, ax2 = plt.subplots(figsize=(10, 8))
feat_imp.head(20).plot(kind="barh", ax=ax2, color="steelblue")
ax2.invert_yaxis()
ax2.set_xlabel("Mean |SHAP value|")
ax2.set_title("Model 1 — XGBoost: Top 20 Feature Importances (SHAP)")
plt.tight_layout()
shap_path = os.path.join(OUT_DIR, "model1_xgboost_shap_importance.png")
plt.savefig(shap_path, dpi=150)
plt.close()
print(f"  SHAP importance saved → {shap_path}")

print("\n  Model 1 complete.\n")
