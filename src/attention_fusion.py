"""
attention_fusion.py
===================
Three-Tower + Rule Attention-Based Feature Fusion (Table 2 final row & Table 3).

Directly addresses the professor's guidance:
  * "Try attention-based fusion (after concatenating feature vectors of each
     detector) instead of XGBoost."
  * "Fused feature vector processed through a MLP and attention fusion can be
     input for both classifier and anomaly detector."

How it stays 100% leak-free
---------------------------
For each invoice (aligned by Invoice_Number):
  * Tabular modality  : scaled 31 tabular features + Tower 1 MLP log-probs (OOF on train)
  * Temporal modality : Tower 2 BiLSTM log-probs (OOF on train) + is_lstm_covered flag
  * Graph modality    : scaled 21 graph features + Tower 3 GNN-proxy log-probs (OOF on train)
  * Rule modality     : Rule-based detector log-probs + is_rule_fired flag

Each modality is projected to a common d_model=96 token via its own MLP encoder,
processed by a Multi-Head Self-Attention + FFN block across the 4 modality tokens,
and aggregated via learned scalar Attention Pooling into a single 96-dim fused
feature vector h_fused -> classifier head (11 classes).

Also saves per-class mean modality attention weights (explainability!) and
optional validation-only logit calibration (--calibrate).

Run (from src/):
    python attention_fusion.py --split split_supplier --calibrate
    python attention_fusion.py --split split_time --calibrate
    python attention_fusion.py --epochs 3 --sample 30000    # smoke test
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from config import CLASS_NAMES, DATA_DIR, NUM_CLASSES, SEED, out_path
from evaluation import binary_from_multiclass, compare_models, evaluate, save_eval
from fusion import adjust_probs, load_source, tune_offsets
from shared_preprocessing_v2 import DatasetV2


# ═══════════════════════════════════════════════════════════════════════ model
class ModalityEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x):
        return self.net(x)


class ThreeTowerAttentionFusion(nn.Module):
    """4-modality Cross-Attention + Gated Attention Pooling -> 96-d fused vector -> 11 classes."""

    def __init__(self, tab_dim: int, seq_dim: int, graph_dim: int, rule_dim: int,
                 d_model: int = 96, n_heads: int = 4, dropout: float = 0.15,
                 num_classes: int = NUM_CLASSES):
        super().__init__()
        self.enc_tab = ModalityEncoder(tab_dim, d_model, dropout)
        self.enc_seq = ModalityEncoder(seq_dim, d_model, dropout)
        self.enc_graph = ModalityEncoder(graph_dim, d_model, dropout)
        self.enc_rule = ModalityEncoder(rule_dim, d_model, dropout)

        self.mod_emb = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

        self.pool_attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x_tab, x_seq, x_graph, x_rule, return_details: bool = False):
        tokens = torch.stack([
            self.enc_tab(x_tab),
            self.enc_seq(x_seq),
            self.enc_graph(x_graph),
            self.enc_rule(x_rule),
        ], dim=1) + self.mod_emb                               # (B, 4, D)

        attn_out, _ = self.mha(tokens, tokens, tokens, need_weights=False)
        tokens = self.norm1(tokens + attn_out)
        tokens = self.norm2(tokens + self.ffn(tokens))

        scores = self.pool_attn(tokens).squeeze(-1)            # (B, 4)
        weights = torch.softmax(scores, dim=1)                 # (B, 4)
        pooled = (tokens * weights.unsqueeze(-1)).sum(dim=1)   # (B, D)
        fused = self.fusion_mlp(pooled)                        # (B, D)
        logits = self.classifier(fused)                        # (B, C)

        if return_details:
            return logits, weights, fused
        return logits


# ═══════════════════════════════════════════════════════════════════════ data prep
def _aligned_probs(df_part: pd.DataFrame, split_col: str, part: str) -> dict:
    """Load RULE/MLP/LSTM/GNN probability CSVs aligned to df_part['Invoice_Number']."""
    ids = df_part["Invoice_Number"]
    y_ref = df_part["label_encoded"].values
    out = {}
    for tag in ("RULE", "MLP", "LSTM", "GNN"):
        src = load_source(tag, part, split_col)
        merged = pd.DataFrame({"Invoice_Number": ids}).merge(src, on="Invoice_Number", how="left")
        if merged[f"_y_{tag}"].isna().any():
            raise ValueError(f"{part}/{tag}: missing Invoice_Numbers after merge")
        mismatches = (merged[f"_y_{tag}"].values.astype(int) != y_ref).sum()
        if mismatches:
            raise ValueError(f"{part}/{tag}: {mismatches} true_label mismatches")
        cols = [f"{tag}_{c}" for c in CLASS_NAMES]
        out[tag] = merged[cols].values.astype(np.float32)
    return out


def _prob_to_logp(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-6, 1.0)).astype(np.float32)


def _activity_flag(p: np.ndarray) -> np.ndarray:
    """1.0 when a sparse source (LSTM / RULE) differs from uniform 1/11 prior, else 0.0."""
    prior = 1.0 / NUM_CLASSES
    active = (np.max(np.abs(p - prior), axis=1) > 1e-4).astype(np.float32)
    return active[:, None]


def build_modality_tensors(train_df, val_df, test_df, ds: DatasetV2, split_col: str):
    tab_cols = ds.TABULAR_FEATURES
    graph_cols = ds.GRAPH_FEATURES

    # Scale tabular & graph raw features (fit on train only)
    sc_tab = StandardScaler()
    Xtab_tr = sc_tab.fit_transform(train_df[tab_cols].values.astype(np.float32))
    Xtab_va = sc_tab.transform(val_df[tab_cols].values.astype(np.float32))
    Xtab_te = sc_tab.transform(test_df[tab_cols].values.astype(np.float32))

    sc_gr = StandardScaler()
    Xgr_tr = sc_gr.fit_transform(train_df[graph_cols].values.astype(np.float32))
    Xgr_va = sc_gr.transform(val_df[graph_cols].values.astype(np.float32))
    Xgr_te = sc_gr.transform(test_df[graph_cols].values.astype(np.float32))

    p_tr = _aligned_probs(train_df, split_col, "train")
    p_va = _aligned_probs(val_df, split_col, "val")
    p_te = _aligned_probs(test_df, split_col, "test")

    # Standardize log-probabilities per source (fit on train only)
    lp_tr, lp_va, lp_te = {}, {}, {}
    for tag in ("RULE", "MLP", "LSTM", "GNN"):
        sc_p = StandardScaler()
        lp_tr[tag] = sc_p.fit_transform(_prob_to_logp(p_tr[tag])).astype(np.float32)
        lp_va[tag] = sc_p.transform(_prob_to_logp(p_va[tag])).astype(np.float32)
        lp_te[tag] = sc_p.transform(_prob_to_logp(p_te[tag])).astype(np.float32)

    def pack(Xtab, Xgr, lp, raw_p):
        m_tab = np.hstack([Xtab, lp["MLP"]]).astype(np.float32)
        m_seq = np.hstack([lp["LSTM"], _activity_flag(raw_p["LSTM"])]).astype(np.float32)
        m_gr = np.hstack([Xgr, lp["GNN"]]).astype(np.float32)
        m_rule = np.hstack([lp["RULE"], _activity_flag(raw_p["RULE"])]).astype(np.float32)
        return m_tab, m_seq, m_gr, m_rule

    tr_m = pack(Xtab_tr, Xgr_tr, lp_tr, p_tr)
    va_m = pack(Xtab_va, Xgr_va, lp_va, p_va)
    te_m = pack(Xtab_te, Xgr_te, lp_te, p_te)
    return tr_m, va_m, te_m, p_te


@torch.no_grad()
def predict_details(model, tensors, device, batch_size=2048):
    model.eval()
    n = len(tensors[0])
    probs, weights = [], []
    for i in range(0, n, batch_size):
        bt = [torch.from_numpy(arr[i:i + batch_size]).to(device) for arr in tensors]
        logits, w, _ = model(*bt, return_details=True)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        weights.append(w.cpu().numpy())
    return np.concatenate(probs, axis=0), np.concatenate(weights, axis=0)


# ═══════════════════════════════════════════════════════════════════════ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split_supplier", choices=["split_supplier", "split_time"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--weight", default="none", choices=["none", "sqrt"],
                    help="class weighting in CrossEntropyLoss (default 'none', matching fusion --sweep)")
    ap.add_argument("--calibrate", action="store_true",
                    help="apply per-class logit offsets tuned on VALIDATION only")
    ap.add_argument("--sample", type=int, default=None, help="subsample TRAIN rows (smoke test)")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 65)
    print(f"  THREE-TOWER ATTENTION FEATURE FUSION (split={args.split}, device={device})")
    print("=" * 65)

    print("\n[1/5] Loading DatasetV2 features + aligned OOF/val/test detector outputs ...")
    ds = DatasetV2(DATA_DIR, split_col=args.split)
    train_df, val_df, test_df = ds.graph_splits(split_col=args.split)
    if args.sample and args.sample < len(train_df):
        parts = [g.sample(min(len(g), max(1, int(args.sample * len(g) / len(train_df)))), random_state=SEED)
                 for _, g in train_df.groupby("label_encoded")]
        train_df = pd.concat(parts, ignore_index=True)
        print(f"  [--sample] using {len(train_df):,} train rows")

    tr_m, va_m, te_m, raw_p_te = build_modality_tensors(train_df, val_df, test_df, ds, args.split)
    y_tr = train_df["label_encoded"].values.astype(np.int64)
    y_va = val_df["label_encoded"].values.astype(np.int64)
    y_te = test_df["label_encoded"].values.astype(np.int64)

    dims = [a.shape[1] for a in tr_m]
    print(f"  train={len(y_tr):,}  val={len(y_va):,}  test={len(y_te):,}")
    print(f"  modality input dims: Tabular={dims[0]}  Temporal={dims[1]}  Graph={dims[2]}  Rule={dims[3]}")

    print(f"\n[2/5] Training Attention Fusion (d_model={args.d_model}, heads={args.heads}, weight={args.weight}) ...")
    model = ThreeTowerAttentionFusion(*dims, d_model=args.d_model, n_heads=args.heads,
                                      dropout=args.dropout).to(device)
    if args.weight == "sqrt":
        present = np.unique(y_tr)
        bw = compute_class_weight("balanced", classes=present, y=y_tr)
        w = np.ones(NUM_CLASSES, dtype=np.float32)
        w[present] = np.sqrt(bw)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, device=device))
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    tr_ds = TensorDataset(*[torch.from_numpy(a) for a in tr_m], torch.from_numpy(y_tr))
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True)

    best_f1, best_state, best_epoch, bad = -1.0, None, 0, 0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tot_loss = 0.0
        for xt, xs, xg, xr, yb in tr_loader:
            xt, xs, xg, xr, yb = xt.to(device), xs.to(device), xg.to(device), xr.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xt, xs, xg, xr), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            tot_loss += loss.item() * len(yb)

        val_prob, _ = predict_details(model, va_m, device)
        val_f1 = f1_score(y_va, val_prob.argmax(axis=1), average="macro",
                          labels=range(NUM_CLASSES), zero_division=0)
        scheduler.step(val_f1)
        mark = ""
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            mark = "  <- new best"
        else:
            bad += 1
        print(f"  epoch {ep:2d}/{args.epochs}: loss={tot_loss/len(y_tr):.4f}  "
              f"val_macro_F1={val_f1:.4f}  ({time.time()-t0:.1f}s){mark}")
        if bad >= args.patience:
            print(f"  Early stopping at epoch {ep} (best epoch {best_epoch}, val_macro_F1={best_f1:.4f}).")
            break

    model.load_state_dict(best_state)
    torch.save(best_state, out_path("models", f"attention_fusion_{args.split}.pth"))

    print("\n[3/5] Predicting validation & test probabilities ...")
    val_prob, _ = predict_details(model, va_m, device)
    test_prob, test_attn = predict_details(model, te_m, device)

    if args.calibrate:
        offsets, vf = tune_offsets(val_prob, y_va)
        val_prob = adjust_probs(val_prob, offsets)
        test_prob = adjust_probs(test_prob, offsets)
        print(f"  val-tuned class offsets applied (val macro-F1 {best_f1:.4f} -> {vf:.4f}): "
              + ", ".join(f"{CLASS_NAMES[i].split('_')[0]}{offsets[i]:+.2f}"
                          for i in range(NUM_CLASSES) if offsets[i]))

    for part, frame, prob in (("val", val_df, val_prob), ("test", test_df, test_prob)):
        p_df = pd.DataFrame(prob, columns=[f"ATTN_{c}" for c in CLASS_NAMES])
        p_df.insert(0, "Invoice_Number", frame["Invoice_Number"].values)
        p_df["true_label"] = frame["label_encoded"].values
        p_df.to_csv(out_path("probabilities", f"attention_fusion_{args.split}_{part}_probabilities.csv"),
                    index=False)

    print("\n[4/5] Test-set evaluation (multiclass & binary) ...")
    res = evaluate(y_te, test_prob, CLASS_NAMES)
    save_eval(res, out_path("tables"), f"attention_fusion_{args.split}")

    yb, pb, yb_pred = binary_from_multiclass(y_te, test_prob, normal_idx=0)
    res_bin = evaluate(yb, pb, ["Normal", "Fraud"], y_pred_override=yb_pred)
    save_eval(res_bin, out_path("tables"), f"attention_fusion_binary_{args.split}")

    # Modality attention explainability table (average attention weight per true class)
    attn_df = pd.DataFrame(test_attn, columns=["Tabular", "Temporal", "Graph", "Rule"])
    attn_df["Class"] = [CLASS_NAMES[i] for i in y_te]
    mod_summary = attn_df.groupby("Class").mean().reindex(CLASS_NAMES)
    mod_summary.to_csv(out_path("tables", f"attention_fusion_{args.split}_modality_weights.csv"))
    print("\nMean learned modality attention weights by true class:")
    print(mod_summary.round(4).to_string())

    print(f"\n[5/5] Table 2 — all towers vs Score Fusion vs Attention Fusion ({args.split})")
    preds = {
        "Rule-Based Detector": (y_te, raw_p_te["RULE"]),
        "Tabular MLP Tower": (y_te, raw_p_te["MLP"]),
        "Temporal BiLSTM Tower": (y_te, raw_p_te["LSTM"]),
        "Structural/Graph Tower": (y_te, raw_p_te["GNN"]),
    }
    t2 = compare_models(preds, CLASS_NAMES)

    # Append Score Fusion row from saved overall/per-class tables if available
    sf_ov_path = out_path("tables", f"fusion_{args.split}_overall_metrics.csv")
    if os.path.exists(sf_ov_path):
        sf = pd.read_csv(sf_ov_path).iloc[0]
        t2.loc["Three-Tower Score Fusion"] = [
            sf["Accuracy"], sf["Balanced_Accuracy"], sf["Macro_Precision"],
            sf["Macro_Recall"], sf["Macro_F1"], sf["Weighted_F1"], sf["Macro_PR_AUC"],
        ]
    t2.loc["Three-Tower Attention Fusion"] = [
        res.overall["Accuracy"], res.overall["Balanced_Accuracy"],
        res.overall["Macro_Precision"], res.overall["Macro_Recall"],
        res.overall["Macro_F1"], res.overall["Weighted_F1"], res.overall["Macro_PR_AUC"],
    ]
    t2.to_csv(out_path("tables", f"table2_model_comparison_{args.split}.csv"))
    if args.split == "split_supplier":
        t2.to_csv(out_path("tables", "table2_model_comparison.csv"))
    print(t2.round(4).to_string())
    print("\n  Attention Fusion complete.\n")


if __name__ == "__main__":
    main()

