"""
generate_oof_train_probs.py
=============================
Generates LEAK-FREE out-of-fold (OOF) TRAIN probabilities for MLP, LSTM, and
GNN-proxy -- the piece your professor specifically flagged: "ensure ... the
XGBoost fusion using out-of-fold predictions from the three towers."

FOLDS ARE SUPPLIER-GROUPED (cv_groups.py): the test set is supplier-disjoint, so
OOF folds must be too. Random invoice folds gave optimistic OOF probabilities
(macro-F1 0.753 vs 0.709 on unseen suppliers; grouped folds gave 0.724).

WHY ONLY TRAIN (not val/test)
-------------------------------
model1_mlp_v2.py / model3_lstm_v2.py / model4_gnn_v2.py's VAL and TEST
probabilities are already leak-free -- val/test rows were never used to fit
those models. The only optimistic/leaky probabilities are the saved TRAIN
predictions (each tower predicting on the exact rows it was trained on).
This script re-derives ONLY the train predictions, via K-fold: for each
fold, train a FRESH (reduced-budget) model on the other K-1 folds and
predict on the held-out fold, so every train-row's fusion input probability
comes from a model that never saw that row. Rule-based detector doesn't
need this at all (it's deterministic, not trained -- its existing train
probabilities are already leak-free by construction).

COMPUTE NOTE: fold models use a SMALLER budget than the final towers (they
only need to be "reasonable", not final-quality, since their only job is
producing calibrated OOF probabilities for the meta-classifier to train on).
Default K=3. Expect this to take a while -- it's training 3 folds x 3
towers = 9 models. Run with --towers to do one at a time if you'd rather
split this across sessions.

Run (from src/):
    python generate_oof_train_probs.py                     # all 3 towers, K=3
    python generate_oof_train_probs.py --towers mlp         # just one tower
    python generate_oof_train_probs.py --n-folds 3 --mlp-epochs 15 --gnn-rounds 400 --lstm-epochs 15
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

from config import DATA_DIR, CLASS_NAMES, NUM_CLASSES, SEED, out_path, SEQ_WINDOW, SEQ_STRIDE
from shared_preprocessing_v2 import DatasetV2
from cv_groups import build_fold_groups
from model1_mlp_v2 import SharedTabularMLP, predict_proba as mlp_predict_proba
from model3_lstm_v2 import BiLSTMAttention, predict_proba as lstm_predict_proba


# ═══════════════════════════════════════════════════════════════════════ MLP fold training
def train_mlp_fold(X_tr, y_tr, X_ho, device, epochs, lr=0.0015, batch_size=256):
    present = np.unique(y_tr)
    w = compute_class_weight("balanced", classes=present, y=y_tr)
    alpha = np.ones(NUM_CLASSES, dtype=np.float32)
    alpha[present] = np.sqrt(w)      # same sqrt-compression as model1_mlp_v2.py; raw balanced
                                      # weights (~100x spread) made fold MLPs over-predict rare
                                      # classes (OOF macro-F1 0.53 vs 0.71 for the final MLP)
    model = SharedTabularMLP(in_features=X_tr.shape[1], num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(alpha, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    Xt = torch.tensor(X_tr.values, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.int64)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, yt),
                                          batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    return mlp_predict_proba(model, X_ho, device)


def run_mlp_oof(ds, split_col, n_folds, epochs, device):
    print("\n" + "=" * 60 + "\n  OOF: Tower 1 (MLP)\n" + "=" * 60)
    train_df, _, _ = ds.graph_splits(split_col=split_col)
    feats = ds.TABULAR_FEATURES + ds.GRAPH_FEATURES
    X, y = ds.get_X_y(train_df, feats)
    X, _, _ = ds.scale(X, X.iloc[:1])     # fit scaler on full train (consistent w/ final model)
    y = y.values
    ids = train_df.Invoice_Number.values

    oof = np.zeros((len(X), NUM_CLASSES), dtype=np.float32)
    groups = build_fold_groups(DATA_DIR, ids)      # supplier-disjoint folds (see cv_groups.py)
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    for i, (tr_idx, ho_idx) in enumerate(skf.split(X, y, groups)):
        t0 = time.time()
        prob = train_mlp_fold(X.iloc[tr_idx], y[tr_idx], X.iloc[ho_idx], device, epochs)
        oof[ho_idx] = prob
        print(f"  fold {i+1}/{n_folds} done in {time.time()-t0:.1f}s")

    f1 = f1_score(y, oof.argmax(axis=1), average="macro", labels=range(NUM_CLASSES), zero_division=0)
    print(f"  OOF train macro-F1: {f1:.4f} (sanity check -- should be in the same ballpark "
          f"as the final model's VAL macro-F1, not wildly higher)")
    save_oof(oof, ids, y, "MLP", split_col, "train")


# ═══════════════════════════════════════════════════════════════════════ GNN-proxy fold training
def train_gnn_fold(X_tr, y_tr, X_ho, n_estimators=400, max_depth=6, lr=0.04):
    sw = compute_sample_weight("balanced", y_tr)
    dtrain = xgb.DMatrix(X_tr, label=y_tr, weight=sw)
    params = dict(objective="multi:softprob", num_class=NUM_CLASSES, max_depth=max_depth,
                  learning_rate=lr, subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                  gamma=0.05, tree_method="hist", seed=SEED, nthread=4)
    booster = xgb.train(params, dtrain, num_boost_round=n_estimators, verbose_eval=False)
    return booster.predict(xgb.DMatrix(X_ho))


def run_gnn_oof(ds, split_col, n_folds, n_estimators):
    print("\n" + "=" * 60 + "\n  OOF: Tower 3 (GNN-proxy)\n" + "=" * 60)
    train_df, _, _ = ds.graph_splits(split_col=split_col)
    feats = ds.TABULAR_FEATURES + ds.GRAPH_FEATURES
    X, y = ds.get_X_y(train_df, feats)
    y = y.values
    ids = train_df.Invoice_Number.values

    oof = np.zeros((len(X), NUM_CLASSES), dtype=np.float32)
    groups = build_fold_groups(DATA_DIR, ids)      # supplier-disjoint folds (see cv_groups.py)
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    for i, (tr_idx, ho_idx) in enumerate(skf.split(X, y, groups)):
        t0 = time.time()
        prob = train_gnn_fold(X.iloc[tr_idx], y[tr_idx], X.iloc[ho_idx], n_estimators=n_estimators)
        oof[ho_idx] = prob
        print(f"  fold {i+1}/{n_folds} done in {time.time()-t0:.1f}s")

    f1 = f1_score(y, oof.argmax(axis=1), average="macro", labels=range(NUM_CLASSES), zero_division=0)
    print(f"  OOF train macro-F1: {f1:.4f}")
    save_oof(oof, ids, y, "GNN", split_col, "train")


# ═══════════════════════════════════════════════════════════════════════ LSTM fold training
def train_lstm_fold(X_tr, y_tr, X_ho, device, epochs, lr=0.001, batch_size=128):
    present = np.unique(y_tr)
    w = compute_class_weight("balanced", classes=present, y=y_tr)
    alpha = np.ones(NUM_CLASSES, dtype=np.float32)
    alpha[present] = np.sqrt(w)
    model = BiLSTMAttention(in_features=X_tr.shape[2], num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(alpha, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.tensor(X_tr, dtype=torch.float32),
                                        torch.tensor(y_tr, dtype=torch.int64)),
        batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    return lstm_predict_proba(model, X_ho, device)


def run_lstm_oof(ds, split_col, n_folds, epochs, device):
    print("\n" + "=" * 60 + "\n  OOF: Tower 2 (LSTM)\n" + "=" * 60)
    seqs = ds.sequence_splits(split_col=split_col, window=SEQ_WINDOW, stride=SEQ_STRIDE)
    X, y, ids = seqs["train"]
    ids = np.array(ids)

    oof = np.zeros((len(X), NUM_CLASSES), dtype=np.float32)
    groups = build_fold_groups(DATA_DIR, ids)      # supplier-disjoint folds (see cv_groups.py)
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    for i, (tr_idx, ho_idx) in enumerate(skf.split(X, y, groups)):
        t0 = time.time()
        prob = train_lstm_fold(X[tr_idx], y[tr_idx], X[ho_idx], device, epochs)
        oof[ho_idx] = prob
        print(f"  fold {i+1}/{n_folds} done in {time.time()-t0:.1f}s")

    f1 = f1_score(y, oof.argmax(axis=1), average="macro", labels=range(NUM_CLASSES), zero_division=0)
    print(f"  OOF train (sequence-level) macro-F1: {f1:.4f}")

    # Map sequence-level OOF -> invoice-level, uncovered invoices get uniform prior
    # (same convention as model3_lstm_v2.py's own invoice-level file).
    train_df, _, _ = ds.tabular_splits(split_col=split_col)
    seq_df = pd.DataFrame(oof, columns=[f"LSTM_{c}" for c in CLASS_NAMES])
    seq_df["Invoice_Number"] = ids
    full = train_df[["Invoice_Number", "label_encoded"]].merge(seq_df, on="Invoice_Number", how="left")
    covered = full[f"LSTM_{CLASS_NAMES[0]}"].notna()
    full.loc[~covered, [f"LSTM_{c}" for c in CLASS_NAMES]] = 1.0 / NUM_CLASSES
    out = full.rename(columns={"label_encoded": "true_label"})
    out = out[["Invoice_Number"] + [f"LSTM_{c}" for c in CLASS_NAMES] + ["true_label"]]
    path = out_path("probabilities", f"model3_lstm_v2_{split_col}_train_oof_probabilities.csv")
    out.to_csv(path, index=False)
    print(f"  saved invoice-level OOF train probabilities: {out.shape} -> {path}")


# ═══════════════════════════════════════════════════════════════════════ shared save helper
def save_oof(prob, ids, y, tag, split_col, name):
    cols = {"MLP": "MLP_", "GNN": "GNN_"}[tag]
    out = pd.DataFrame(prob, columns=[f"{cols}{c}" for c in CLASS_NAMES])
    out.insert(0, "Invoice_Number", ids)
    out["true_label"] = y
    fname = {"MLP": "model1_mlp_v2", "GNN": "model4_gnn_v2"}[tag]
    path = out_path("probabilities", f"{fname}_{split_col}_{name}_oof_probabilities.csv")
    out.to_csv(path, index=False)
    print(f"  saved: {out.shape} -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split_supplier", choices=["split_supplier", "split_time"])
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--mlp-epochs", type=int, default=25)
    ap.add_argument("--lstm-epochs", type=int, default=15)
    ap.add_argument("--gnn-rounds", type=int, default=400)
    ap.add_argument("--towers", nargs="+", default=["mlp", "lstm", "gnn"],
                     choices=["mlp", "lstm", "gnn"],
                     help="run only a subset, e.g. --towers mlp to split work across sessions")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  K={args.n_folds} folds  |  towers={args.towers}")

    ds = DatasetV2(DATA_DIR, split_col=args.split)

    t0 = time.time()
    if "mlp" in args.towers:
        run_mlp_oof(ds, args.split, args.n_folds, args.mlp_epochs, device)
    if "gnn" in args.towers:
        run_gnn_oof(ds, args.split, args.n_folds, args.gnn_rounds)
    if "lstm" in args.towers:
        run_lstm_oof(ds, args.split, args.n_folds, args.lstm_epochs, device)

    print(f"\nAll requested OOF generation complete in {(time.time()-t0)/60:.1f} min.\n")


if __name__ == "__main__":
    main()
