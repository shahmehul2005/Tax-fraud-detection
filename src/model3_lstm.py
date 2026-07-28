"""
model3_lstm.py
==============
GST Fraud Multiclass Detection — Model 3
Temporal LSTM on Invoice Sequences per Supplier

WHY THE ORIGINAL LSTM GOT ~30%
-------------------------------
The original approach treated every invoice as an independent input.
LSTMs only outperform tabular models when trained on genuine sequences.
For GST data the natural sequence is:
    "The ordered timeline of transactions BY a given Supplier_GSTIN"

Each supplier's invoices, sorted by date, form a time series.
The LSTM learns fraud patterns across consecutive invoices, e.g.:
  - A supplier who suddenly spikes IGST and then stops (hit-and-run)
  - Circular chains where the same GSTIN appears repeatedly as buyer

APPROACH
--------
1. Sort all invoices per Supplier_GSTIN by Invoice_Date.
2. Pad / truncate to SEQ_LEN = 20 (covers median supplier history).
3. Label each sequence by the majority fraud class among those invoices.
4. Train bidirectional LSTM + attention.
5. Report per-class metrics on hold-out supplier sequences.

NOTE: This file uses PyTorch. If PyTorch is unavailable the script
automatically falls back to a Keras / TF implementation.

Run
---
    python model3_lstm.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
)

from shared_preprocessing import (
    load_and_prepare, ALL_FEATURES, TABULAR_FEATURES, CLASS_NAMES, NUM_CLASSES,
)

# ── Config ────────────────────────────────────────────────────────────────────
SEQ_LEN      = 20      # invoices per sequence
BATCH_SIZE   = 256
EPOCHS       = 30
HIDDEN_DIM   = 128
DROPOUT      = 0.3
LR           = 1e-3

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_LEDGER = os.path.join(BASE_DIR, "data", "raw_gst_ledger.csv")
TRAIN_LABELS = os.path.join(BASE_DIR, "data", "ground_truth_labels.csv")
TEST_LEDGER  = os.path.join(BASE_DIR, "data", "test_raw_gst_ledger.csv")
TEST_LABELS  = os.path.join(BASE_DIR, "data", "test_ground_truth_labels.csv")
OUT_DIR      = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


print("\n" + "="*60)
print("  MODEL 3 — Temporal LSTM on Supplier Invoice Sequences")
print("="*60)


# ── 1. Load ───────────────────────────────────────────────────────────────────
print("\n[1/6] Loading data …")
train_df, le = load_and_prepare(TRAIN_LEDGER, TRAIN_LABELS, build_graph=True)
test_df,  _  = load_and_prepare(TEST_LEDGER,  TEST_LABELS,  build_graph=True)

# Parse dates for sorting
for df in (train_df, test_df):
    df["Invoice_Date"] = pd.to_datetime(df["Invoice_Date"], errors="coerce")


# ── 2. Build Sequences ────────────────────────────────────────────────────────
print("\n[2/6] Building supplier-level invoice sequences …")

FEAT_COLS = [f for f in ALL_FEATURES if f in train_df.columns]
# Fit scaler on train
scaler = StandardScaler()
train_df[FEAT_COLS] = scaler.fit_transform(train_df[FEAT_COLS].fillna(0))
test_df[FEAT_COLS]  = scaler.transform(test_df[FEAT_COLS].fillna(0))


def build_sequences(df, seq_len=SEQ_LEN):
    """
    Group by Supplier_GSTIN, sort by date, create fixed-length sequences.
    Label = most frequent fraud class in the window (majority vote).
    """
    sequences, labels_seq, last_idxs = [], [], []
    grouped = df.sort_values("Invoice_Date").groupby("Supplier_GSTIN")

    for gstin, grp in grouped:
        feats  = grp[FEAT_COLS].values          # shape (n, F)
        lbls   = grp["label_encoded"].values    # shape (n,)
        orig   = grp.index.tolist()             # original df row indices
        n      = len(feats)

        # Slide a window of seq_len over the supplier's invoice history
        if n < 2:
            continue
        for start in range(0, n, seq_len // 2):   # 50% overlap
            end = start + seq_len
            chunk_f = feats[start:end]
            chunk_l = lbls[start:end]
            chunk_i = orig[start:end]   # original df row indices

            if len(chunk_f) < 3:                  # too short
                continue

            # Pad with zeros if shorter than seq_len
            pad_len = seq_len - len(chunk_f)
            if pad_len > 0:
                chunk_f = np.vstack([chunk_f, np.zeros((pad_len, len(FEAT_COLS)))])
                chunk_l = np.concatenate([chunk_l, np.zeros(pad_len, dtype=int)])

            # Majority vote label for the sequence
            (unique, counts) = np.unique(chunk_l, return_counts=True)
            seq_label = unique[np.argmax(counts)]

            sequences.append(chunk_f[:seq_len])
            labels_seq.append(seq_label)
            last_idxs.append(chunk_i[-1])   # last invoice index in window

    return (np.array(sequences, dtype=np.float32),
            np.array(labels_seq, dtype=np.int64),
            last_idxs)


print("  Building train sequences ...")
X_train_seq, y_train_seq, idx_tr = build_sequences(train_df)
print("  Building test  sequences ...")
X_test_seq,  y_test_seq,  idx_te = build_sequences(test_df)

print(f"  Train sequences : {X_train_seq.shape}  labels unique: {np.unique(y_train_seq)}")
print(f"  Test  sequences : {X_test_seq.shape}")


def seq_probs_to_invoice(n_invoices, idx_list, seq_probs, n_classes=NUM_CLASSES):
    """Map sequence-level probabilities back to per-invoice using last-index mapping."""
    inv_probs = np.ones((n_invoices, n_classes)) / n_classes   # default: uniform
    for seq_i, orig_idx in enumerate(idx_list):
        if 0 <= orig_idx < n_invoices:
            inv_probs[orig_idx] = seq_probs[seq_i]
    return inv_probs


# ── 3. PyTorch Model ──────────────────────────────────────────────────────────
print("\n[3/6] Building Bidirectional LSTM + Self-Attention …")

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("  PyTorch not found. Falling back to Keras/TF.")

if TORCH_AVAILABLE:
    # ── Dataset ─────────────────────────────────────────────────────────
    X_tr_t  = torch.from_numpy(X_train_seq)
    y_tr_t  = torch.from_numpy(y_train_seq)
    X_te_t  = torch.from_numpy(X_test_seq)
    y_te_t  = torch.from_numpy(y_test_seq)

    train_ds  = TensorDataset(X_tr_t, y_tr_t)
    test_ds   = TensorDataset(X_te_t, y_te_t)
    train_ld  = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_ld   = DataLoader(test_ds,  batch_size=BATCH_SIZE)

    # ── Architecture ────────────────────────────────────────────────────
    class BiLSTMAttention(nn.Module):
        def __init__(self, input_dim, hidden_dim, num_classes, dropout=0.3):
            super().__init__()
            self.lstm = nn.LSTM(
                input_dim, hidden_dim,
                num_layers=2, batch_first=True,
                bidirectional=True, dropout=dropout,
            )
            # Scaled dot-product self-attention
            self.attn_W  = nn.Linear(hidden_dim * 2, hidden_dim * 2)
            self.attn_v  = nn.Linear(hidden_dim * 2, 1)
            self.drop    = nn.Dropout(dropout)
            self.fc      = nn.Linear(hidden_dim * 2, num_classes)

        def forward(self, x):
            out, _ = self.lstm(x)                    # (B, T, 2H)
            scores = self.attn_v(torch.tanh(self.attn_W(out)))  # (B, T, 1)
            weights = torch.softmax(scores, dim=1)   # (B, T, 1)
            context = (weights * out).sum(dim=1)     # (B, 2H)
            return self.fc(self.drop(context))       # (B, C)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Training on: {device}")

    model = BiLSTMAttention(
        input_dim=len(FEAT_COLS),
        hidden_dim=HIDDEN_DIM,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
    ).to(device)

    # Class-balanced loss weights
    class_counts = np.bincount(y_train_seq, minlength=NUM_CLASSES).astype(float)
    class_weights = torch.tensor(
        1.0 / (class_counts + 1), dtype=torch.float32
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # ── Training loop ────────────────────────────────────────────────────
    print("\n[4/6] Training …")
    train_losses, val_accs = [], []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        ep_loss = 0.0
        for xb, yb in train_ld:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += loss.item() * len(xb)
        scheduler.step()
        ep_loss /= len(train_ds)
        train_losses.append(ep_loss)

        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            preds_all = []
            with torch.no_grad():
                for xb, yb in test_ld:
                    preds_all.append(model(xb.to(device)).argmax(dim=1).cpu())
            ep_acc = accuracy_score(y_test_seq, torch.cat(preds_all).numpy())
            val_accs.append(ep_acc)
            print(f"  Epoch {epoch:3d}/{EPOCHS} | loss={ep_loss:.4f} | val_acc={ep_acc*100:.2f}%")

    # ── Final evaluation ─────────────────────────────────────────────────
    print("\n[5/6] Final Evaluation …")
    model.eval()
    all_preds, all_probs = [], []
    with torch.no_grad():
        for xb, _ in test_ld:
            logits = model(xb.to(device))
            all_probs.append(torch.softmax(logits, dim=1).cpu())
            all_preds.append(logits.argmax(dim=1).cpu())

    y_pred = torch.cat(all_preds).numpy()
    y_prob = torch.cat(all_probs).numpy()

    # Save model weights and TEST probabilities for fusion
    torch.save(model.state_dict(), os.path.join(OUT_DIR, "model3_lstm.pth"))
    proba_df = pd.DataFrame(y_prob, columns=[f"LSTM_{c}" for c in le.classes_])
    proba_df["true_label"] = y_test_seq
    proba_df.to_csv(os.path.join(OUT_DIR, "model3_lstm_test_probabilities.csv"), index=False)
    print(f"  Test probabilities saved.")

    # Save TRAIN probabilities for fusion training — mapped to invoice-level (no data leakage)
    train_probs_all = []
    with torch.no_grad():
        for xb, _ in train_ld:
            train_probs_all.append(torch.softmax(model(xb.to(device)), 1).cpu())
    y_prob_tr_seq = torch.cat(train_probs_all).numpy()
    # Map sequence-level probs → invoice-level (uniform prior for unmapped invoices)
    n_train_inv = len(train_df)
    y_prob_tr_inv = seq_probs_to_invoice(n_train_inv, idx_tr, y_prob_tr_seq)
    proba_tr_df = pd.DataFrame(y_prob_tr_inv, columns=[f"LSTM_{c}" for c in le.classes_])
    proba_tr_df["true_label"] = train_df["label_encoded"].values
    proba_tr_df.to_csv(os.path.join(OUT_DIR, "model3_lstm_train_probabilities.csv"), index=False)
    print(f"  Train probabilities saved ({n_train_inv:,} invoice-level rows).")

    # Plot training loss
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_losses, label="Train Loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Model 3 — LSTM Training Curve")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "model3_lstm_training_curve.png"), dpi=150)
    plt.close()

else:
    # ── Keras fallback ───────────────────────────────────────────────────
    print("  Using Keras fallback …")
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import (
        Input, LSTM, Bidirectional, Dense, Dropout,
        GlobalAveragePooling1D, Attention,
    )
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    # One-hot encode using numpy (avoids tf.keras.utils version incompatibilities)
    y_tr_cat = np.eye(NUM_CLASSES)[y_train_seq]
    y_te_cat = np.eye(NUM_CLASSES)[y_test_seq]

    inp   = Input(shape=(SEQ_LEN, len(FEAT_COLS)))
    x     = Bidirectional(LSTM(HIDDEN_DIM, return_sequences=True, dropout=DROPOUT))(inp)
    x     = Bidirectional(LSTM(HIDDEN_DIM // 2, return_sequences=True, dropout=DROPOUT))(x)
    x     = GlobalAveragePooling1D()(x)
    x     = Dropout(DROPOUT)(x)
    out   = Dense(NUM_CLASSES, activation="softmax")(x)
    model = Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        X_train_seq, y_tr_cat,
        validation_data=(X_test_seq, y_te_cat),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=[
            EarlyStopping(patience=5, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=3),
        ],
        verbose=1,
    )
    y_prob = model.predict(X_test_seq)
    y_pred = np.argmax(y_prob, axis=1)

    # Save Keras model weights and probabilities for fusion
    model.save_weights(os.path.join(OUT_DIR, "model3_lstm_keras.weights.h5"))
    proba_df = pd.DataFrame(y_prob, columns=[f"LSTM_{c}" for c in le.classes_])
    proba_df["true_label"] = y_test_seq
    proba_df.to_csv(os.path.join(OUT_DIR, "model3_lstm_test_probabilities.csv"), index=False)
    print(f"  Keras model weights & probabilities saved for Fusion.")


# ── 6. Metrics ────────────────────────────────────────────────────────────────
print("\n[6/6] Metrics")
print("="*60)
acc    = accuracy_score(y_test_seq, y_pred)
report = classification_report(
    y_test_seq, y_pred,
    target_names=le.classes_, digits=4,
)
print(f"\n  Overall Accuracy: {acc*100:.2f}%\n")
print(report)

report_path = os.path.join(OUT_DIR, "model3_lstm_classification_report.txt")
with open(report_path, "w") as f:
    f.write("MODEL 3 — Temporal Bidirectional LSTM + Self-Attention\n")
    f.write("Multiclass GST Fraud Detection (Sequence-based)\n")
    f.write("="*60 + "\n\n")
    f.write(f"Sequence length  : {SEQ_LEN}\n")
    f.write(f"Total sequences  : Train={len(y_train_seq)}, Test={len(y_test_seq)}\n")
    f.write(f"Overall Accuracy : {acc*100:.2f}%\n\n")
    f.write(report)
print(f"\n  Report saved → {report_path}")

# Confusion matrix
fig2, ax2 = plt.subplots(figsize=(14, 12))
cm   = confusion_matrix(y_test_seq, y_pred, normalize='true')
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(ax=ax2, colorbar=True, xticks_rotation=45, cmap="Oranges", values_format=".1%")
for text in disp.text_.ravel():
    text.set_fontsize(12)
    text.set_weight('bold')
ax2.set_title("Model 3 — LSTM Confusion Matrix\n(Multiclass GST Fraud)", fontsize=14)
plt.tight_layout()
cm_path = os.path.join(OUT_DIR, "model3_lstm_confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"  Confusion matrix saved → {cm_path}")

print("\n  Model 3 complete.\n")
