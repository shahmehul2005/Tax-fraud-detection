"""
model1_mlp_v2.py
=================
Tower 1 -- Graph-Augmented Tabular MLP, rebuilt on the v2 dataset.

Changes from v1 (model1_mlp.py)
--------------------------------
* Features come from shared_preprocessing_v2.DatasetV2.graph_splits(), so
  graph features are fit on TRAIN-split edges only (v1 built the graph on
  train+test combined -- leakage).
* Registry/HSN-derived features (Buyer_GSTIN_Suspect, Rate_Mismatch, etc.)
  are included -- these are the features that give F1/F6/F9 a real signal.
* Class imbalance handled via inverse-frequency weights in CrossEntropyLoss
  (NOT SMOTE: SMOTE would interpolate fake graph
  positions, and would make this tower's training distribution inconsistent
  with Tower 2/3's un-oversampled data, which matters once we fuse them).
* Saves TRAIN, VAL and TEST probabilities (val is new -- v1 had no val set
  at all, which is why there was nothing to do early stopping against).
* Evaluated through evaluation.py so every number matches Tables 2/3's format.

Run (from src/):
    python model1_mlp_v2.py                      # full run
    python model1_mlp_v2.py --sample 20000 --epochs 3   # quick smoke test
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from sklearn.utils.class_weight import compute_class_weight

from config import DATA_DIR, CLASS_NAMES, NUM_CLASSES, SEED, out_path
from shared_preprocessing_v2 import DatasetV2
from evaluation import evaluate, save_eval


class SharedTabularMLP(nn.Module):
    # Back to smaller capacity (128/64, between the original v1 size and the
    # inflated 256/128 tried earlier) + no BatchNorm. Rationale: on the FULL
    # dataset (4073 F6 / 4575 F9 train rows -- not a few-shot regime), Focal
    # Loss + this net's higher capacity produced a bit-for-bit FROZEN val
    # recall (F6=0.012, F9=0.003 across 34 straight epochs) while train
    # recall was a perfect 1.0 the whole time, with precision still 1.0 (no
    # false alarms). That combination -- perfect train fit, frozen near-zero
    # val recall, zero false positives -- points to an extremely NARROW,
    # barely-above-threshold decision boundary that fits the exact training
    # rows but doesn't generalize, rather than a broad rule built around the
    # (confirmed clean, train/val/test-consistent) Buyer_GSTIN_Suspect
    # feature. Smaller capacity discourages memorizing such a narrow region.
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class FocalLoss(nn.Module):
    """
    Standard multiclass focal loss (Lin et al., 2017): FL = -alpha_t * (1-p_t)^gamma * log(p_t).
    Down-weights the loss contribution of already-well-classified (easy, usually
    majority-class) examples so gradient signal concentrates on hard/rare
    examples, WITHOUT the extreme per-class weight ratio (~100x) that caused
    the earlier oscillating-loss run, and without any interaction with batch
    composition (works fine with plain shuffling -- no custom sampler needed).
    alpha (per-class weight) is the SQUARE ROOT of inverse-frequency balanced
    weight, which compresses the ~100x spread down to ~10x -- still imbalance-
    aware, but gentler.
    """
    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma

    def forward(self, logits, target):
        log_p = torch.log_softmax(logits, dim=1)
        log_pt = log_p.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        at = self.alpha[target]
        loss = -at * (1 - pt).pow(self.gamma) * log_pt
        return loss.mean()


def build_loaders(X, y, batch_size, shuffle, balanced_sampling=False):
    Xt = torch.tensor(X.values, dtype=torch.float32)
    yt = torch.tensor(y.values, dtype=torch.int64)
    ds = TensorDataset(Xt, yt)
    if balanced_sampling:
        # Class-BALANCED MINI-BATCH SAMPLING, not SMOTE: every row drawn is a
        # real invoice (with replacement across epochs for rare classes) --
        # no interpolated/synthetic rows are ever created. This replaces the
        # old inverse-frequency LOSS weighting (which had up to ~100x spread
        # between Normal and Hit-and-Run and caused the loss landscape to be
        # unstable -- see the oscillating val macro-F1 in the first full run).
        counts = np.bincount(y.values, minlength=NUM_CLASSES).astype(np.float64)
        per_class_w = 1.0 / np.maximum(counts, 1)
        sample_w = per_class_w[y.values]
        sampler = WeightedRandomSampler(sample_w, num_samples=len(ds), replacement=True)
        return DataLoader(ds, batch_size=batch_size, sampler=sampler)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def predict_proba(model, X, device):
    model.eval()
    Xt = torch.tensor(X.values, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = model(Xt)
        prob = torch.softmax(logits, dim=1).cpu().numpy()
    return prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split_supplier",
                     choices=["split_supplier", "split_time"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.0015)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--sched-patience", type=int, default=5)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--loss", choices=["weighted_ce", "focal"], default="weighted_ce",
                     help="weighted_ce keeps providing gradient pressure on confident-"
                          "correct examples (builds a wider margin); focal suppresses "
                          "it once confident, which produced a frozen/non-generalizing "
                          "F6/F9 boundary in testing.")
    ap.add_argument("--sample", type=int, default=None,
                     help="subsample TRAINING rows for a quick smoke test")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("\n" + "=" * 60)
    print("  TOWER 1 — Graph-Augmented Tabular MLP (v2)")
    print("=" * 60)

    # ── 1. Load + features (leakage-free graph, fit on TRAIN edges only) ──────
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
    X_train, X_val, X_test, _ = ds.scale(X_train, X_val, X_test)
    print(f"  train={len(X_train):,}  val={len(X_val):,}  test={len(X_test):,}  "
          f"features={len(feats)} (tabular={len(ds.TABULAR_FEATURES)}, "
          f"graph={len(ds.GRAPH_FEATURES)})")

    # ── 2. Imbalance handling: Focal Loss with MODERATE (sqrt-compressed)
    #        per-class alpha, plain shuffled batches -- see FocalLoss docstring
    #        above for why: two earlier attempts (raw inverse-frequency loss
    #        weighting -> oscillating/unstable training; class-balanced
    #        WeightedRandomSampler + BatchNorm -> F9 recall frozen bit-for-bit
    #        at 0.003 for 15 straight epochs) both failed on F6/F9 specifically,
    #        despite XGBoost solving them near-perfectly (F1 > 0.98) on the
    #        identical feature set -- confirming the data/features are fine and
    #        isolating this to the MLP's optimization setup.
    print("\n[2/5] Setting up Focal Loss (sqrt-compressed class weights, no SMOTE) ...")
    counts = np.bincount(y_train.values, minlength=NUM_CLASSES)
    print("  train counts:", {CLASS_NAMES[i]: int(counts[i]) for i in range(NUM_CLASSES)})
    present = np.unique(y_train.values)
    balanced_w = compute_class_weight("balanced", classes=present, y=y_train.values)
    alpha = np.ones(NUM_CLASSES, dtype=np.float32)
    alpha[present] = np.sqrt(balanced_w)
    print("  focal alpha (sqrt of balanced weight):",
          {CLASS_NAMES[i]: round(float(alpha[i]), 2) for i in range(NUM_CLASSES)})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[3/5] Training on {device} (loss={args.loss}, weight_decay={args.weight_decay}) ...")
    model = SharedTabularMLP(in_features=X_train.shape[1], num_classes=NUM_CLASSES).to(device)
    if args.loss == "focal":
        criterion = FocalLoss(alpha=torch.tensor(alpha, device=device), gamma=2.0)
    else:
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(alpha, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=args.sched_patience)
    train_loader = build_loaders(X_train, y_train, args.batch_size,
                                  shuffle=True, balanced_sampling=False)

    watch_classes = ["F6_Fake_GSTIN", "F9_GST_Mismatch", "Temporal_Hit_and_Run"]
    best_val_f1, best_state, patience, bad_epochs = -1.0, None, args.patience, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        t0 = time.time()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total_loss += loss.item()

        val_prob = predict_proba(model, X_val, device)
        val_res = evaluate(y_val.values, val_prob, CLASS_NAMES)
        val_f1 = val_res.overall["Macro_F1"]
        scheduler.step(val_f1)
        lr_now = optimizer.param_groups[0]["lr"]

        # Mean predicted P(class) on TRUE rows of that class -- distinguishes
        # "probability is low but rising, almost crossing the argmax threshold"
        # from "probability is genuinely near-zero, the model isn't trying".
        f6_idx, f9_idx = CLASS_NAMES.index("F6_Fake_GSTIN"), CLASS_NAMES.index("F9_GST_Mismatch")
        f6_mask = (y_val.values == f6_idx)
        f9_mask = (y_val.values == f9_idx)
        mean_p_f6 = val_prob[f6_mask, f6_idx].mean() if f6_mask.any() else float("nan")
        mean_p_f9 = val_prob[f9_mask, f9_idx].mean() if f9_mask.any() else float("nan")

        # Also check TRAIN-set recall on the watch classes: if this stays at 0
        # too, it's an optimization failure (model never fits even its own
        # training data for that class); if TRAIN recall is high but VAL is
        # low, that's overfitting/generalization instead -- different fix.
        if epoch == 1 or epoch % 3 == 0:
            train_prob_sub = predict_proba(model, X_train.iloc[:20000], device)
            train_res = evaluate(y_train.values[:20000], train_prob_sub, CLASS_NAMES)
            train_watch = "  ".join(
                f"{c.split('_')[0]}_trainrec={train_res.per_class.loc[c, 'Recall']:.3f}"
                for c in watch_classes)
        else:
            train_watch = ""

        watch_str = "  ".join(
            f"{c.split('_')[0]}_rec={val_res.per_class.loc[c, 'Recall']:.3f}"
            for c in watch_classes)
        print(f"  Epoch [{epoch:3d}/{args.epochs}] loss={total_loss/len(train_loader):.4f}  "
              f"val_macro_F1={val_f1:.4f}  val_bal_acc={val_res.overall['Balanced_Accuracy']:.4f}  "
              f"lr={lr_now:.2e}  {watch_str}  mean_P(F6|trueF6)={mean_p_f6:.3f}  "
              f"mean_P(F9|trueF9)={mean_p_f9:.3f}  ({time.time()-t0:.1f}s)" +
              (f"\n      [train check] {train_watch}" if train_watch else ""))

        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1, bad_epochs = val_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  Early stopping (no val improvement for {patience} epochs).")
                break

    model.load_state_dict(best_state)
    print(f"  Restored best checkpoint (val macro F1={best_val_f1:.4f}).")

    # ── 4. Save probabilities (train/val/test) for the fusion step later ───────
    print("\n[4/5] Saving probabilities ...")
    torch.save(model.state_dict(), out_path("models", f"model1_mlp_v2_{args.split}.pth"))
    for name, X, y, ids in (
        ("train", X_train, y_train, train_df.Invoice_Number),
        ("val", X_val, y_val, val_df.Invoice_Number),
        ("test", X_test, y_test, test_df.Invoice_Number),
    ):
        prob = predict_proba(model, X, device)
        out = pd.DataFrame(prob, columns=[f"MLP_{c}" for c in CLASS_NAMES])
        out.insert(0, "Invoice_Number", ids.values)
        out["true_label"] = y.values
        out.to_csv(out_path("probabilities", f"model1_mlp_v2_{args.split}_{name}_probabilities.csv"),
                   index=False)
        print(f"  saved {name} probabilities: {out.shape}")

    # ── 5. Evaluation ───────────────────────────────────────────────────────────
    print("\n[5/5] Test-set evaluation")
    test_prob = predict_proba(model, X_test, device)
    res = evaluate(y_test.values, test_prob, CLASS_NAMES)
    save_eval(res, out_path("towers"), f"tower1_mlp_{args.split}")
    print("\n  Tower 1 (MLP v2) complete.\n")


if __name__ == "__main__":
    main()
