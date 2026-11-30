"""
label_scarcity.py
=================
Table 14 — Performance Under Limited Fraud Labels.

Protocol (from professor's spec):
  * Keep 100% of Normal training rows; progressively subsample ONLY the known
    fraud classes in TRAIN to: 100%, 50%, 25%, 10%, 5% (stratified per fraud class).
  * Validation and Test sets stay 100% fixed.
  * At each label fraction, report:
      - Baseline_Macro_F1      : XGBoost on tabular features only
      - ThreeTower_Macro_F1    : MLP + GNN-proxy + Rule-Based fusion (closed-set)
      - Proposed_Known_MacroF1 : Closed-set known-class Macro F1 with open-set gate
      - Unknown_Precision / Recall / F1 / AUROC : LOFTO mean (Confidence + Anomaly, feature-level AE)

Note on compute:
  * The feature-level Autoencoder is fitted ONCE on Normal-validation rows (since
    Normal training/val data does not change across fraud-label fractions).
  * Full 10-class LOFTO x 5 fractions = 50 XGBoost fits (~60-90 min on CPU).
    Use `--held-out F2 F6 F8 F9` for a fast ~25 min run or `--held-out all`
    for the full 10-class average.

Run (from src/):
    python label_scarcity.py                              # full 10-class LOFTO across 5 fractions
    python label_scarcity.py --held-out F2 F6 F8 F9       # faster 4-class subset
    python label_scarcity.py --sample 60000 --rounds 80   # quick smoke test
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.preprocessing import QuantileTransformer
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from torch.utils.data import DataLoader, TensorDataset

from config import CLASS_NAMES, DATA_DIR, NUM_CLASSES, SEED, out_path
from evaluation import evaluate
from fusion import load_source
from lofto import Autoencoder, evaluate_rule, pct_rank, resolve_classes
from model1_mlp_v2 import FocalLoss, SharedTabularMLP, predict_proba as mlp_predict
from shared_preprocessing_v2 import DatasetV2


def subsample_frauds(train_df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Keep 100% of Normal rows; keep `frac` of each fraud class in train_df."""
    if frac >= 0.9999:
        return train_df.reset_index(drop=True)
    parts = [train_df[train_df["label_encoded"] == 0]]
    rng = np.random.RandomState(seed)
    for c in range(1, NUM_CLASSES):
        sub = train_df[train_df["label_encoded"] == c]
        n = max(5, int(round(len(sub) * frac)))
        parts.append(sub.sample(n=min(len(sub), n), random_state=int(rng.randint(0, 10**6))))
    return pd.concat(parts, ignore_index=True)


def fit_xgb(Xtr, ytr, Xva, yva, Xte, rounds=300, use_weights=True):
    sw = compute_sample_weight("balanced", ytr) if use_weights else None
    dtr = xgb.DMatrix(Xtr, label=ytr, weight=sw)
    params = dict(objective="multi:softprob", num_class=NUM_CLASSES, max_depth=6,
                  learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=3, gamma=0.05, tree_method="hist",
                  seed=SEED, nthread=4)
    booster = xgb.train(params, dtr, num_boost_round=rounds, verbose_eval=False)
    return booster.predict(xgb.DMatrix(Xva)), booster.predict(xgb.DMatrix(Xte))


def fit_closed_set_three_tower(train_df, val_df, test_df, ds: DatasetV2,
                               feats_all, rounds_gnn=350, mlp_epochs=15):
    """Train MLP + GNN-proxy on the subsampled train_df, blend with Rule probabilities
    using validation-weighted / logistic stack on val -> predict on test."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr, ytr = ds.get_X_y(train_df, feats_all)
    Xva, yva = ds.get_X_y(val_df, feats_all)
    Xte, yte = ds.get_X_y(test_df, feats_all)
    Xtr_s, Xva_s, Xte_s, _ = ds.scale(Xtr, Xva, Xte)

    # 1. Tower 1 (MLP)
    present = np.unique(ytr.values)
    bw = compute_class_weight("balanced", classes=present, y=ytr.values)
    alpha = np.ones(NUM_CLASSES, dtype=np.float32)
    alpha[present] = np.sqrt(bw)
    mlp = SharedTabularMLP(Xtr_s.shape[1], NUM_CLASSES).to(device)
    crit = FocalLoss(torch.tensor(alpha, device=device), gamma=2.0)
    opt = torch.optim.Adam(mlp.parameters(), lr=1.5e-3, weight_decay=1e-3)
    loader = DataLoader(TensorDataset(torch.tensor(Xtr_s.values, dtype=torch.float32),
                                      torch.tensor(ytr.values, dtype=torch.int64)),
                        batch_size=512, shuffle=True)
    best_f1, best_st = -1.0, None
    for _ in range(mlp_epochs):
        mlp.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(mlp(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), 5.0)
            opt.step()
        p_va = mlp_predict(mlp, Xva_s, device)
        f1 = f1_score(yva.values, p_va.argmax(1), average="macro", labels=range(NUM_CLASSES), zero_division=0)
        if f1 > best_f1:
            best_f1, best_st = f1, {k: v.cpu().clone() for k, v in mlp.state_dict().items()}
    mlp.load_state_dict(best_st)
    mlp_va = mlp_predict(mlp, Xva_s, device)
    mlp_te = mlp_predict(mlp, Xte_s, device)

    # 2. Tower 3 (GNN-proxy on all 52 features)
    gnn_va, gnn_te = fit_xgb(Xtr.values, ytr.values, Xva.values, yva.values, Xte.values,
                             rounds=rounds_gnn, use_weights=True)

    # 3. Rule-based detector probabilities (deterministic, independent of label scarcity)
    rule_va = load_source("RULE", "val", "split_supplier").set_index("Invoice_Number") \
        .loc[val_df["Invoice_Number"].values, [f"RULE_{c}" for c in CLASS_NAMES]].values
    rule_te = load_source("RULE", "test", "split_supplier").set_index("Invoice_Number") \
        .loc[test_df["Invoice_Number"].values, [f"RULE_{c}" for c in CLASS_NAMES]].values

    # Combine val/test via a clean meta-XGBoost fit on val (half val fit / half eval or log-prob blend)
    # Use log-probability weighted ensemble tuned on val to avoid any train-split OOF overhead:
    best_blend_f1, best_w = -1.0, (0.2, 0.55, 0.25)
    for wm in (0.15, 0.25):
        for wr in (0.20, 0.30, 0.40):
            wg = 1.0 - wm - wr
            lp = wm * np.log(np.clip(mlp_va, 1e-6, 1)) + wg * np.log(np.clip(gnn_va, 1e-6, 1)) + wr * np.log(np.clip(rule_va, 1e-6, 1))
            f1 = f1_score(yva.values, lp.argmax(1), average="macro", labels=range(NUM_CLASSES), zero_division=0)
            if f1 > best_blend_f1:
                best_blend_f1, best_w = f1, (wm, wg, wr)

    wm, wg, wr = best_w
    test_lp = wm * np.log(np.clip(mlp_te, 1e-6, 1)) + wg * np.log(np.clip(gnn_te, 1e-6, 1)) + wr * np.log(np.clip(rule_te, 1e-6, 1))
    test_prob = np.exp(test_lp - test_lp.max(axis=1, keepdims=True))
    test_prob /= test_prob.sum(axis=1, keepdims=True)
    res = evaluate(yte.values, test_prob, CLASS_NAMES)
    return res.overall["Macro_F1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fractions", nargs="+", type=float, default=[1.0, 0.50, 0.25, 0.10, 0.05])
    ap.add_argument("--held-out", nargs="*", default=["all"], help="F1..F9, HR, or all")
    ap.add_argument("--rounds", type=int, default=250, help="XGBoost rounds")
    ap.add_argument("--mlp-epochs", type=int, default=15)
    ap.add_argument("--q", type=float, default=0.95)
    ap.add_argument("--claim", type=float, default=0.5)
    ap.add_argument("--sample", type=int, default=None, help="optional max train rows cap (smoke test)")
    args = ap.parse_args()
    held_outs = resolve_classes(args.held_out)

    print("\n" + "=" * 70)
    print("  TABLE 14 — Performance Under Limited Fraud Labels")
    print("=" * 70)

    ds = DatasetV2(DATA_DIR, split_col="split_supplier")
    tr_full, va_df, te_df = ds.graph_splits(split_col="split_supplier")
    if args.sample and args.sample < len(tr_full):
        parts = [g.sample(min(len(g), max(1, int(args.sample * len(g) / len(tr_full)))), random_state=SEED)
                 for _, g in tr_full.groupby("label_encoded")]
        tr_full = pd.concat(parts, ignore_index=True)
        print(f"  [--sample] capped full train to {len(tr_full):,} rows")

    tab_feats = ds.TABULAR_FEATURES
    all_feats = ds.TABULAR_FEATURES + ds.GRAPH_FEATURES

    Xva_all = va_df[all_feats].values.astype(np.float32)
    yva = va_df["label_encoded"].values
    Xte_all = te_df[all_feats].values.astype(np.float32)
    yte = te_df["label_encoded"].values
    Xva_tab = va_df[tab_feats].values.astype(np.float32)
    Xte_tab = te_df[tab_feats].values.astype(np.float32)

    # Fit feature-level Autoencoder ONCE on Normal-validation rows
    print("\n[setup] Fitting feature-level Autoencoder on Normal-val rows (shared across fractions) ...")
    nv = yva == 0
    qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=SEED).fit(Xva_all[nv])
    Sref, Ste = qt.transform(Xva_all[nv]), qt.transform(Xte_all)
    ae = Autoencoder(Sref.shape[1], seed=SEED).fit(Sref)
    r_anom = pct_rank(ae.score(Sref), ae.score(Ste))
    f_anom = r_anom >= args.q

    rows = []
    for frac in args.fractions:
        t0 = time.time()
        tr_sub = subsample_frauds(tr_full, frac, SEED)
        Xtr_tab = tr_sub[tab_feats].values.astype(np.float32)
        Xtr_all = tr_sub[all_feats].values.astype(np.float32)
        ytr = tr_sub["label_encoded"].values
        n_fraud = int((ytr != 0).sum())
        print(f"\n--- Fraud label fraction = {int(frac*100)}%  (train total={len(ytr):,}, fraud={n_fraud:,}) ---")

        # 1. Tabular XGBoost Baseline
        _, p_base = fit_xgb(Xtr_tab, ytr, Xva_tab, yva, Xte_tab, rounds=args.rounds, use_weights=True)
        base_f1 = evaluate(yte, p_base, CLASS_NAMES).overall["Macro_F1"]

        # 2. Closed-set Three-Tower (MLP + GNN-proxy + Rule)
        three_f1 = fit_closed_set_three_tower(tr_sub, va_df, te_df, ds, all_feats,
                                              rounds_gnn=args.rounds, mlp_epochs=args.mlp_epochs)

        # 3. Proposed Open-Set (LOFTO mean with Confidence + Anomaly on feature AE)
        l_metrics = []
        for h in held_outs:
            keep = ytr != h
            _, Pte = fit_xgb(Xtr_all[keep], ytr[keep], Xva_all, yva, Xte_all,
                             rounds=args.rounds, use_weights=True)
            pred_known = Pte.argmax(axis=1)
            unk_true = yte == h
            fraud_cols = [k for k in range(1, NUM_CLASSES) if k != h]
            max_frd = Pte[:, fraud_cols].max(axis=1)
            u_frd = 1.0 - max_frd
            f_conf = max_frd < args.claim
            flag = f_conf & f_anom
            score = np.minimum(u_frd, r_anom)
            l_metrics.append(evaluate_rule(flag, score, unk_true, yte, pred_known, h))
        lm = pd.DataFrame(l_metrics).mean()

        row = {
            "Fraud_Labels_Available": f"{int(frac*100)}%",
            "Train_Fraud_Samples": n_fraud,
            "Baseline_Macro_F1": round(base_f1, 4),
            "Three_Tower_Macro_F1": round(three_f1, 4),
            "Proposed_Known_Macro_F1": round(float(lm["KnownClass_MacroF1"]), 4),
            "Unknown_Precision": round(float(lm["Unknown_Precision"]), 4),
            "Unknown_Recall": round(float(lm["Unknown_Recall"]), 4),
            "Unknown_F1": round(float(lm["Unknown_F1"]), 4),
            "AUROC": round(float(lm["AUROC"]), 4),
        }
        rows.append(row)
        print(f"  done in {time.time()-t0:.0f}s | Base={row['Baseline_Macro_F1']:.4f}  "
              f"3Tower={row['Three_Tower_Macro_F1']:.4f}  KnownMF1={row['Proposed_Known_Macro_F1']:.4f}  "
              f"UnkF1={row['Unknown_F1']:.4f}  AUROC={row['AUROC']:.4f}")

    t14 = pd.DataFrame(rows)
    t14.to_csv(out_path("tables", "table14_label_scarcity.csv"), index=False)
    print("\n" + "=" * 70 + "\nTABLE 14 — Performance Under Limited Fraud Labels\n" + "=" * 70)
    print(t14.to_string(index=False))
    print(f"\n  Saved: {out_path('tables', 'table14_label_scarcity.csv')}\n")


if __name__ == "__main__":
    main()

