"""
model1_mlp.py
=============
GST Fraud Multiclass Detection — Model 1 (MLP PyTorch Backend)
Graph-Augmented Multilayer Perceptron

Key design decisions
--------------------
* Multiclass target: 11 classes (Normal + 10 fraud typologies)
* Replacing XGBoost: Replaced tree-based gradient boosting with a Deep 
  Learning pipeline (MLP) to eliminate spatial biases with sequence data.
* Inverse Frequency PU-learning mapping natively into PyTorch CE Loss.

Run
---
    python model1_mlp.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE

from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
)

from shared_preprocessing import (
    load_and_prepare, get_X_y, scale_features, CLASS_NAMES, NUM_CLASSES,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_LEDGER  = os.path.join(BASE_DIR, "data", "raw_gst_ledger.csv")
TRAIN_LABELS  = os.path.join(BASE_DIR, "data", "ground_truth_labels.csv")
TEST_LEDGER   = os.path.join(BASE_DIR, "data", "test_raw_gst_ledger.csv")
TEST_LABELS   = os.path.join(BASE_DIR, "data", "test_ground_truth_labels.csv")
OUT_DIR       = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. Load Data ──────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  MODEL 1 — Graph-Augmented Tabular MLP")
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

# ── 3. PyTorch Architecture ────────────────────────────────────────────────────
print("\n[3/5] Defining PyTorch MLP Architecture …")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  Compute Bound to : {device}")

class SharedTabularMLP(nn.Module):
    def __init__(self, in_features, num_classes):
        super(SharedTabularMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        return self.net(x)

model = SharedTabularMLP(in_features=X_train.shape[1], num_classes=NUM_CLASSES).to(device)

# ── 4. Training Loop ────────────────────────────────────────────────────────
print("\n[4/5] Training Deep Tabular MLP…")

print("  Applying SMOTE to balance the Tabular arrays natively...")
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

X_tr_t = torch.tensor(X_train_res.values, dtype=torch.float32)
y_tr_t = torch.tensor(y_train_res.values, dtype=torch.int64)
X_te_t = torch.tensor(X_test.values, dtype=torch.float32)
y_te_t = torch.tensor(y_test.values, dtype=torch.int64)

train_dataset = TensorDataset(X_tr_t, y_tr_t)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

# Since SMOTE physically balances the classes to a 1:1 ratio, we use unweighted CrossEntropy
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)

epochs = 40
for epoch in range(1, epochs + 1):
    model.train()
    total_loss = 0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        optimizer.zero_grad()
        out = model(batch_X)
        loss = criterion(out, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    if epoch % 5 == 0 or epoch == epochs:
        print(f"  Epoch [{epoch}/{epochs}] Average Loss: {total_loss/len(train_loader):.4f}")

model.eval()
with torch.no_grad():
    logits = model(X_te_t.to(device))
    y_prob = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()
    y_pred = logits.argmax(dim=1).cpu().numpy()

# Save State Dict
import os
torch.save(model.state_dict(), os.path.join(OUT_DIR, "model1_mlp.pth"))

# Save TEST probabilities for fusion evaluation
proba_df = pd.DataFrame(y_prob, columns=[f"MLP_{c}" for c in le.classes_])
proba_df["true_label"] = y_test.values
proba_df.to_csv(os.path.join(OUT_DIR, "model1_mlp_test_probabilities.csv"), index=False)
print(f"  Test probabilities saved.")

# Save TRAIN probabilities for fusion training (no data leakage)
# X_tr_t holds SMOTE-resampled data — use original X_train instead
X_tr_orig_t = torch.tensor(X_train.values, dtype=torch.float32)
with torch.no_grad():
    logits_tr = model(X_tr_orig_t.to(device))
    y_prob_tr = torch.nn.functional.softmax(logits_tr, dim=1).cpu().numpy()
proba_tr_df = pd.DataFrame(y_prob_tr, columns=[f"MLP_{c}" for c in le.classes_])
proba_tr_df["true_label"] = y_train.values
proba_tr_df.to_csv(os.path.join(OUT_DIR, "model1_mlp_train_probabilities.csv"), index=False)
print(f"  Train probabilities saved for Fusion.")

# ── 5. Evaluation ─────────────────────────────────────────────────────────────
print("\n[5/5] Evaluation Results")
print("="*60)
acc = accuracy_score(y_test, y_pred)
print(f"\n  Overall MLP Accuracy: {acc*100:.2f}%\n")

report = classification_report(
    y_test, y_pred,
    target_names=le.classes_,
    digits=4,
)
print(report)

# Save text report
report_path = os.path.join(OUT_DIR, "model1_mlp_classification_report.txt")
with open(report_path, "w") as f:
    f.write("MODEL 1 — Graph-Augmented MLP (PyTorch Backend)\n")
    f.write("Multiclass GST Fraud Detection\n")
    f.write("="*60 + "\n\n")
    f.write(f"Overall MLP Accuracy: {acc*100:.2f}%\n\n")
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
ax.set_title("Model 1 — MLP Confusion Matrix\n(Multiclass GST Fraud)", fontsize=14)
plt.tight_layout()
cm_path = os.path.join(OUT_DIR, "model1_mlp_confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"  Confusion matrix saved → {cm_path}")

print("\n  Model 1 (MLP Variant) complete.\n")
