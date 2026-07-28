"""
extract_mlp_train_probs.py
===========================
One-shot script to generate model1_mlp_train_probabilities.csv
from the already-saved model1_mlp.pth WITHOUT retraining.

Run this instead of re-running model1_mlp.py:
    python extract_mlp_train_probs.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from shared_preprocessing import load_and_prepare, get_X_y, scale_features, NUM_CLASSES

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_LEDGER = os.path.join(BASE_DIR, "data", "raw_gst_ledger.csv")
TRAIN_LABELS = os.path.join(BASE_DIR, "data", "ground_truth_labels.csv")
TEST_LEDGER  = os.path.join(BASE_DIR, "data", "test_raw_gst_ledger.csv")
TEST_LABELS  = os.path.join(BASE_DIR, "data", "test_ground_truth_labels.csv")
OUT_DIR      = os.path.join(BASE_DIR, "outputs")

MLP_PTH = os.path.join(OUT_DIR, "model1_mlp.pth")

print("\n  Loading data …")
train_df, le = load_and_prepare(TRAIN_LEDGER, TRAIN_LABELS, build_graph=True)
test_df, _   = load_and_prepare(TEST_LEDGER,  TEST_LABELS,  build_graph=True)

X_train_raw, y_train = get_X_y(train_df, use_graph=True)
X_test_raw,  y_test  = get_X_y(test_df,  use_graph=True)
X_train, X_test, _   = scale_features(X_train_raw, X_test_raw)

print(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")

# Recreate the exact same architecture used in model1_mlp.py
class SharedTabularMLP(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SharedTabularMLP(in_features=X_train.shape[1], num_classes=NUM_CLASSES).to(device)
model.load_state_dict(torch.load(MLP_PTH, map_location=device))
model.eval()
print(f"  Loaded weights from {MLP_PTH}")

# Generate train probabilities on the original (non-SMOTE) training set
X_tr_t = torch.tensor(X_train.values, dtype=torch.float32)
with torch.no_grad():
    logits = model(X_tr_t.to(device))
    y_prob_tr = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()

proba_tr_df = pd.DataFrame(y_prob_tr, columns=[f"MLP_{c}" for c in le.classes_])
proba_tr_df["true_label"] = y_train.values
out_path = os.path.join(OUT_DIR, "model1_mlp_train_probabilities.csv")
proba_tr_df.to_csv(out_path, index=False)
print(f"\n  [OK] Saved {y_prob_tr.shape[0]:,} rows -> {out_path}")
print("  Done -- you can now run model5_attention_fusion.py")
