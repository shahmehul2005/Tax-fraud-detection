"""
model3_lstm_v2.py
==================
Tower 2 -- Temporal BiLSTM with self-attention, rebuilt on v2.

Sliding-window (window=20, stride=10) per-supplier sequences from
shared_preprocessing_v2.DatasetV2.sequence_splits(), which was verified
 to fix v1's two bugs:
  1. v1 iterated a SHUFFLED train DataLoader when building train
     probabilities for fusion, then mapped results back using UNSHUFFLED
     positions -- the saved "train" LSTM probabilities were scrambled noise.
  2. v1 padded short windows with label 0, and because its LabelEncoder
     re-sorted classes alphabetically, label 0 silently meant
     F1_Fake_Invoice (not "no label" and not Normal) -- padded sequences
     were mislabeled.
Here, every sequence's label is read directly from its window's REAL last
invoice (verified: 100% match in a spot check), and train/val/test
probabilities are saved by Invoice_Number, never by array position.

Coverage caveat (also true of v1, not a new regression): with stride=10,
only ~9% of invoices are the "last" invoice of some window, so only ~9% of
invoices get a real LSTM opinion. Tower 2 is evaluated at SEQUENCE level
here (matching v1's own "LSTM evaluated at sequence level" framing) AND an
invoice-level probability file is produced for fusion, where uncovered
invoices get a flat 1/11 "no opinion" vector (same convention as
rule_based_detector.py).

Run (from src/):
    python model3_lstm_v2.py                              # full run
    python model3_lstm_v2.py --epochs 5 --sample 5000      # quick smoke test
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight

from config import DATA_DIR, CLASS_NAMES, NUM_CLASSES, SEED, out_path, SEQ_WINDOW, SEQ_STRIDE
from shared_preprocessing_v2 import DatasetV2
from evaluation import evaluate, save_eval


class BiLSTMAttention(nn.Module):
    """BiLSTM (128 hidden x 2 layers) + scalar self-attention over the time
    axis -> weighted context vector -> linear classifier. Matches v1's
    architecture (same design, just correctly wired to real labels)."""
    def __init__(self, in_features, num_classes, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(in_features, hidden, num_layers=layers, batch_first=True,
                             bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.attn = nn.Linear(hidden * 2, 1)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)                      # (B, T, 2H)
        scores = self.attn(out).squeeze(-1)         # (B, T)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)   # (B, T, 1)
        context = (out * weights).sum(dim=1)         # (B, 2H)
        return self.fc(context)


def predict_proba(model, X, device, batch_size=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i:i + batch_size], dtype=torch.float32).to(device)
            out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split_supplier",
                     choices=["split_supplier", "split_time"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--sample", type=int, default=None,
                     help="subsample TRAIN sequences for a quick smoke test")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("\n" + "=" * 60)
    print("  TOWER 2 — Temporal BiLSTM with Self-Attention (v2)")
    print("=" * 60)

    # ── 1. Build leakage-free, correctly-labeled sequences ─────────────────────
    print(f"\n[1/6] Building sliding-window sequences (window={SEQ_WINDOW}, "
          f"stride={SEQ_STRIDE}, split={args.split}) ...")
    ds = DatasetV2(DATA_DIR, split_col=args.split)
    seqs = ds.sequence_splits(split_col=args.split, window=SEQ_WINDOW, stride=SEQ_STRIDE)
    X_train, y_train, ids_train = seqs["train"]
    X_val, y_val, ids_val = seqs["val"]
    X_test, y_test, ids_test = seqs["test"]

    if args.sample and args.sample < len(X_train):
        idx = np.random.RandomState(SEED).choice(len(X_train), args.sample, replace=False)
        X_train, y_train = X_train[idx], y_train[idx]
        ids_train = [ids_train[i] for i in idx]
        print(f"  [--sample] using {len(X_train):,} of the full training sequences")

    print(f"  train={len(X_train):,}  val={len(X_val):,}  test={len(X_test):,}  "
          f"sequence shape={X_train.shape[1:]}")

    train_df, val_df, test_df = ds.tabular_splits(split_col=args.split)
    for name, ids in (("train", ids_train), ("val", ids_val), ("test", ids_test)):
        frame = {"train": train_df, "val": val_df, "test": test_df}[name]
        cov = frame.Invoice_Number.isin(set(ids)).mean()
        print(f"  invoice-level coverage ({name}): {cov*100:.1f}% of invoices "
              f"are the last invoice of some sequence")

    # ── 2. Class weights (sqrt-compressed, same approach that worked for Tower 1) ─
    print("\n[2/6] Computing class weights on sequence labels ...")
    present = np.unique(y_train)
    balanced_w = compute_class_weight("balanced", classes=present, y=y_train)
    alpha = np.ones(NUM_CLASSES, dtype=np.float32)
    alpha[present] = np.sqrt(balanced_w)
    print("  class weights:", {CLASS_NAMES[i]: round(float(alpha[i]), 2) for i in range(NUM_CLASSES)})

    # ── 3. Train ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[3/6] Training on {device} ...")
    model = BiLSTMAttention(in_features=X_train.shape[2], num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(alpha, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.int64)),
        batch_size=args.batch_size, shuffle=True)

    best_f1, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        t0 = time.time()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()

        val_prob = predict_proba(model, X_val, device)
        val_res = evaluate(y_val, val_prob, CLASS_NAMES)
        val_f1 = val_res.overall["Macro_F1"]
        scheduler.step(val_f1)
        print(f"  Epoch [{epoch:3d}/{args.epochs}] loss={total_loss/len(train_loader):.4f}  "
              f"val_macro_F1={val_f1:.4f}  val_bal_acc={val_res.overall['Balanced_Accuracy']:.4f}  "
              f"lr={optimizer.param_groups[0]['lr']:.2e}  ({time.time()-t0:.1f}s)")

        if val_f1 > best_f1 + 1e-4:            # track GLOBAL best, not just most-recent-better
            best_f1, bad_epochs = val_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"  Early stopping (no val improvement for {args.patience} epochs).")
                break

    model.load_state_dict(best_state)
    print(f"  Restored best checkpoint (val macro F1={best_f1:.4f}).")

    # ── 4. Save SEQUENCE-level probabilities + evaluate at sequence level ──────
    print("\n[4/6] Sequence-level test evaluation")
    test_prob = predict_proba(model, X_test, device)
    res = evaluate(y_test, test_prob, CLASS_NAMES)
    save_eval(res, out_path("towers"), f"tower2_lstm_seqlevel_{args.split}")

    torch.save(model.state_dict(), out_path("models", f"model3_lstm_v2_{args.split}.pth"))

    # ── 5. Save INVOICE-level probabilities for fusion (uncovered -> uniform) ──
    print("\n[5/6] Building invoice-level probability files for fusion ...")
    for name, X, ids, frame in (
        ("train", X_train, ids_train, train_df),
        ("val", X_val, ids_val, val_df),
        ("test", X_test, ids_test, test_df),
    ):
        prob = predict_proba(model, X, device)
        seq_df = pd.DataFrame(prob, columns=[f"LSTM_{c}" for c in CLASS_NAMES])
        seq_df["Invoice_Number"] = list(ids)
        full = frame[["Invoice_Number", "label_encoded"]].merge(seq_df, on="Invoice_Number", how="left")
        covered = full[f"LSTM_{CLASS_NAMES[0]}"].notna()
        full.loc[~covered, [f"LSTM_{c}" for c in CLASS_NAMES]] = 1.0 / NUM_CLASSES
        full = full.rename(columns={"label_encoded": "true_label"})
        full = full[["Invoice_Number"] + [f"LSTM_{c}" for c in CLASS_NAMES] + ["true_label"]]
        full.to_csv(out_path("probabilities", f"model3_lstm_v2_{args.split}_{name}_probabilities.csv"),
                   index=False)
        print(f"  saved {name}: {full.shape}  ({covered.mean()*100:.1f}% had a real sequence opinion)")

    # ── 6. Also report invoice-level test metrics (mostly uniform-prior rows,
    #        reported for transparency / comparison to the other towers' tables) ─
    print("\n[6/6] Invoice-level test evaluation (mostly uniform prior -- see coverage above)")
    inv_test = pd.read_csv(out_path("probabilities", f"model3_lstm_v2_{args.split}_test_probabilities.csv"))
    prob_cols = [f"LSTM_{c}" for c in CLASS_NAMES]
    res_inv = evaluate(inv_test["true_label"].values, inv_test[prob_cols].values, CLASS_NAMES)
    save_eval(res_inv, out_path("towers"), f"tower2_lstm_invoicelevel_{args.split}", verbose=False)
    print(f"  Invoice-level Macro F1: {res_inv.overall['Macro_F1']:.4f} "
          f"(low by construction -- most rows are the uninformative uniform prior; "
          f"the sequence-level numbers in step [4/6] are the real measure of this tower)")

    print("\n  Tower 2 (LSTM v2) complete.\n")


if __name__ == "__main__":
    main()
