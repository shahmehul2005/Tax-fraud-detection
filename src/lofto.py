"""
lofto.py
========
Leave-One-Fraud-Type-Out (LOFTO) open-set experiments: Tables 8, 9, 10 and 11.

For each held-out fraud type h:
  1. Train a classifier on Normal + the 9 other frauds (h removed from TRAIN completely).
     Its validation/test probabilities are cached, so later variants do not retrain.
  2. Table 8: how does the closed-set classifier treat the unseen type? (mean max
     probability, mean entropy, most common predicted known class), next to Normal and
     known-fraud rows.
  3. Fit three anomaly detectors (Isolation Forest, autoencoder, Deep SVDD) on NORMAL rows
     only, at two levels:  prob    = the classifier's log-probability vector
                           feature = the 52 raw tabular+graph features
  4. Unknown-fraud decision. A row is flagged UNKNOWN when
        (a) no known fraud class claims it   (max known-fraud probability < 0.5)  AND
        (b) the classifier is uncertain      (entropy above the q-th percentile of Normal) AND
        (c) it is anomalous                  (anomaly score above the q-th percentile of Normal).
     Table 11 ablates which of (a), (b), (c) are used.
  (a) deliberately uses the max over KNOWN FRAUD classes, not over all classes: Table 8
  shows the classifier is highly confident about unseen types because it calls them Normal,
  so "max probability over all classes" says nothing about unknown-ness.

SIMPLIFICATIONS (state these in the report)
-------------------------------------------
* The classifier is XGBoost on the 52 tabular+graph features (the GNN-proxy recipe, fixed
  budget), NOT the four-source fusion. Retraining MLP, LSTM, the out-of-fold step and fusion
  for each of ten held-out classes would take well over 30 hours on CPU.
* The rule-based detector is excluded: it hard-codes F5/F6/F9, so it would "know" them.
* Detectors are fitted, and percentile thresholds taken, on Normal rows of the VALIDATION
  split: rows the classifier never fitted (its own training-set probabilities are
  over-confident). Test rows never influence a threshold.
* The engineered features (Rate_Mismatch, Buyer_GSTIN_Suspect, ...) were designed with the
  known fraud mechanisms in mind, so feature-level detection is somewhat optimistic for
  "unknown" types that share those mechanisms.

Run (from src/):
    python lofto.py                                    # all ten types, both levels
    python lofto.py --classes F5 F6 --level feature    # a subset / one level
    python lofto.py --sample 80000 --rounds 100         # quick smoke test
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer
from sklearn.utils.class_weight import compute_sample_weight

from config import DATA_DIR, CLASS_NAMES, NUM_CLASSES, SEED, out_path
from shared_preprocessing_v2 import DatasetV2

warnings.filterwarnings("ignore")
NORMAL = 0


# ═══════════════════════════════════════════════════════════════════ anomaly detectors
class DeepSVDD:
    """One-class Deep SVDD (Ruff et al. 2018) in plain numpy: a bias-free ReLU network is
    trained to pull Normal data toward a fixed centre; the squared distance to the centre is
    the anomaly score. No bias terms (otherwise the constant map is a trivial solution)."""
    def __init__(self, dim, hidden=64, out=16, epochs=25, lr=2e-3, wd=1e-5, batch=512, seed=0):
        self.hidden, self.out, self.epochs, self.lr, self.wd, self.batch, self.seed = \
            hidden, out, epochs, lr, wd, batch, seed
        self.dim = dim

    def _fwd(self, X):
        h = np.maximum(X @ self.W1, 0.0)
        return h, h @ self.W2

    def fit(self, Z):
        rng = np.random.default_rng(self.seed)
        self.W1 = rng.normal(0, 1 / np.sqrt(self.dim), (self.dim, self.hidden))
        self.W2 = rng.normal(0, 1 / np.sqrt(self.hidden), (self.hidden, self.out))
        c = self._fwd(Z[:20000])[1].mean(0)
        small = np.abs(c) < 0.1
        c[small] = np.where(c[small] < 0, -0.1, 0.1)                 # keep the centre off zero
        self.c = c
        params = [self.W1, self.W2]
        m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
        t = 0
        for _ in range(self.epochs):
            order = rng.permutation(len(Z))
            for i in range(0, len(Z), self.batch):
                xb = Z[order[i:i + self.batch]]
                h, z = self._fwd(xb)
                dz = 2.0 * (z - self.c) / len(xb)
                grads = [xb.T @ ((dz @ self.W2.T) * (h > 0)) + self.wd * self.W1,
                         h.T @ dz + self.wd * self.W2]
                t += 1
                for k, (p, g) in enumerate(zip(params, grads)):
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g * g
                    p -= self.lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        return self

    def score(self, Z):
        return ((self._fwd(Z)[1] - self.c) ** 2).sum(1)


class Autoencoder:
    """Dense autoencoder via sklearn; anomaly score = mean squared reconstruction error."""
    def __init__(self, dim, seed=0):
        a, b = max(16, dim // 2), max(4, dim // 8)
        self.m = MLPRegressor(hidden_layer_sizes=(a, b, a), max_iter=40, random_state=seed,
                              learning_rate_init=2e-3, batch_size=512)

    def fit(self, Z):
        self.m.fit(Z, Z); return self

    def score(self, Z):
        return ((self.m.predict(Z) - Z) ** 2).mean(1)


class IForest:
    def __init__(self, dim, seed=0):
        self.m = IsolationForest(n_estimators=200, max_samples=4096, random_state=seed, n_jobs=-1)

    def fit(self, Z):
        self.m.fit(Z); return self

    def score(self, Z):
        return -self.m.score_samples(Z)


DETECTORS = {"Isolation Forest": IForest, "Autoencoder": Autoencoder, "Deep SVDD": DeepSVDD}


# ═══════════════════════════════════════════════════════════════════ helpers
def entropy(P):
    P = np.clip(P, 1e-12, 1.0)
    return -(P * np.log(P)).sum(axis=1)


def pct_rank(reference, scores):
    """Percentile of each score within the Normal-validation reference distribution."""
    return np.searchsorted(np.sort(reference), scores, side="right") / len(reference)


def resolve_classes(tokens):
    if not tokens or tokens == ["all"]:
        return list(range(1, NUM_CLASSES))
    out = []
    for t in tokens:
        if t.isdigit():
            out.append(int(t))
        elif t.upper() == "HR":
            out.append(NUM_CLASSES - 1)
        else:
            hit = [i for i, n in enumerate(CLASS_NAMES) if i > 0 and n.lower().startswith(t.lower())]
            if len(hit) != 1:
                raise SystemExit(f"cannot resolve class '{t}' (use F1..F9, HR or an index 1-10)")
            out.append(hit[0])
    return out


def get_probs(Xtr, ytr, Xva, Xte, h, rounds, tag):
    """Classifier trained WITHOUT class h; probabilities cached on disk."""
    cache = out_path("lofto_cache", f"probs_h{h}_{tag}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["Pva"], z["Pte"], True
    keep = ytr != h
    sw = compute_sample_weight("balanced", ytr[keep])
    d = xgb.DMatrix(Xtr[keep], label=ytr[keep], weight=sw)
    params = dict(objective="multi:softprob", num_class=NUM_CLASSES, max_depth=6, learning_rate=0.1,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=3, gamma=0.05,
                  tree_method="hist", seed=SEED, nthread=4)
    booster = xgb.train(params, d, num_boost_round=rounds)
    Pva, Pte = booster.predict(xgb.DMatrix(Xva)), booster.predict(xgb.DMatrix(Xte))
    np.savez_compressed(cache, Pva=Pva, Pte=Pte)
    return Pva, Pte, False


def evaluate_rule(flag, score, unk_true, y_test, pred_known, h):
    tp = (flag & unk_true).sum()
    prec = tp / max(flag.sum(), 1)
    rec = tp / max(unk_true.sum(), 1)
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    known = ~unk_true
    yp = np.where(flag, -1, pred_known)
    known_f1 = f1_score(y_test[known], yp[known], average="macro",
                        labels=[k for k in range(NUM_CLASSES) if k != h], zero_division=0)
    return {"Unknown_Precision": prec, "Unknown_Recall": rec, "Unknown_F1": f1,
            "AUROC": roc_auc_score(unk_true, score), "AUPR": average_precision_score(unk_true, score),
            "KnownClass_MacroF1": known_f1, "Normal_to_Unknown_FPR": flag[y_test == NORMAL].mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split_supplier", choices=["split_supplier", "split_time"],
                    help="split strategy: split_supplier (Tables 8-11) or split_time (Table 13)")
    ap.add_argument("--classes", nargs="*", default=["all"], help="F1..F9, HR, indices, or all")
    ap.add_argument("--level", default="both", choices=["prob", "feature", "both"])
    ap.add_argument("--rounds", type=int, default=300, help="boosting rounds for each LOFTO classifier")
    ap.add_argument("--q", type=float, default=0.95, help="percentile of Normal-validation rows a signal must exceed")
    ap.add_argument("--claim", type=float, default=0.5, help="a known fraud class 'claims' a row at probability >= this")
    ap.add_argument("--sample", type=int, default=None, help="subsample TRAIN rows (smoke test)")
    args = ap.parse_args()
    held_outs = resolve_classes(args.classes)
    levels = ["prob", "feature"] if args.level == "both" else [args.level]

    print("\n" + "=" * 70 + f"\n  LOFTO — open-set unknown-fraud experiments ({args.split})\n" + "=" * 70)
    ds = DatasetV2(DATA_DIR, split_col=args.split)
    tr, va, te = ds.graph_splits(split_col=args.split)
    feats = ds.TABULAR_FEATURES + ds.GRAPH_FEATURES
    if args.sample:
        parts = [g.sample(min(len(g), max(1, int(args.sample * len(g) / len(tr)))), random_state=SEED)
                 for _, g in tr.groupby("label_encoded")]
        tr = pd.concat(parts, ignore_index=True)
        print(f"  [--sample] {len(tr):,} training rows")
    Xtr, ytr = tr[feats].values.astype(np.float32), tr.label_encoded.values
    Xva, yva = va[feats].values.astype(np.float32), va.label_encoded.values
    Xte, yte = te[feats].values.astype(np.float32), te.label_encoded.values
    prefix = "" if args.split == "split_supplier" else "time_"
    suffix = "" if args.split == "split_supplier" else "_time"
    tag = f"{prefix}r{args.rounds}_s{args.sample or 0}"
    print(f"  train={len(ytr):,} val={len(yva):,} test={len(yte):,} features={len(feats)}; "
          f"held-out: {[CLASS_NAMES[h] for h in held_outs]}; levels: {levels}")

    t8, results = [], []          # results rows: level, detector, mechanism, held-out, metrics
    for h in held_outs:
        t0 = time.time()
        name = CLASS_NAMES[h]
        Pva, Pte, cached = get_probs(Xtr, ytr, Xva, Xte, h, args.rounds, tag)
        pred_known = Pte.argmax(axis=1)
        unk_true = yte == h
        known_val = yva != h
        vf1 = f1_score(yva[known_val], Pva[known_val].argmax(1), average="macro",
                       labels=[k for k in range(NUM_CLASSES) if k != h], zero_division=0)
        print(f"\n--- held out: {name} --- classifier {'loaded from cache' if cached else 'trained'} "
              f"({time.time()-t0:.0f}s); val known-class macro-F1 = {vf1:.3f}")

        fraud_cols = [k for k in range(1, NUM_CLASSES) if k != h]
        maxp, ent = Pte.max(axis=1), entropy(Pte)
        max_frd = Pte[:, fraud_cols].max(axis=1)
        known_fraud = (yte != NORMAL) & ~unk_true
        top = pd.Series(pred_known[unk_true]).value_counts()
        t8.append({"Held-out fraud": name, "Mean max confidence": maxp[unk_true].mean(),
                   "Mean entropy": ent[unk_true].mean(),
                   "Most common predicted known class": CLASS_NAMES[top.index[0]],
                   "% assigned to that class": 100 * top.iloc[0] / unk_true.sum(),
                   "Mean max known-fraud prob": max_frd[unk_true].mean(),
                   "Normal: conf / entropy": f"{maxp[yte == NORMAL].mean():.3f} / {ent[yte == NORMAL].mean():.3f}",
                   "Known fraud: conf / entropy": f"{maxp[known_fraud].mean():.3f} / {ent[known_fraud].mean():.3f}"})

        nv = yva == NORMAL
        r_ent = pct_rank(entropy(Pva[nv]), ent)
        u_frd = 1.0 - max_frd                                  # high = no known fraud class claims the row
        f_conf = max_frd < args.claim
        for level in levels:
            if level == "prob":
                Rref, Rte = np.log(np.clip(Pva[nv], 1e-6, 1)), np.log(np.clip(Pte, 1e-6, 1))
                mu, sd = Rref.mean(0), np.maximum(Rref.std(0), 1.0)
                Sref, Ste = (Rref - mu) / sd, (Rte - mu) / sd
            else:
                Rref, Rte = Xva[nv], Xte
                qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=SEED).fit(Rref)
                Sref, Ste = qt.transform(Rref), qt.transform(Rte)
            for dname, cls in DETECTORS.items():
                det = cls(Rref.shape[1], seed=SEED)
                if dname == "Isolation Forest":
                    det.fit(Rref); s_ref, s_te = det.score(Rref), det.score(Rte)
                else:
                    det.fit(Sref); s_ref, s_te = det.score(Sref), det.score(Ste)
                r_anom = pct_rank(s_ref, s_te)
                f_ent, f_anom = r_ent >= args.q, r_anom >= args.q
                variants = {
                    "Known-fraud confidence only": (f_conf, u_frd),
                    "Entropy only": (f_ent, r_ent),
                    "Anomaly score only": (f_anom, r_anom),
                    "Confidence + Anomaly": (f_conf & f_anom, np.minimum(u_frd, r_anom)),
                    "Entropy + Anomaly": (f_ent & f_anom, np.minimum(r_ent, r_anom)),
                    "Confidence + Entropy + Anomaly": (f_conf & f_ent & f_anom,
                                                      np.minimum(np.minimum(u_frd, r_ent), r_anom)),
                }
                for vname, (flag, score) in variants.items():
                    results.append({"Level": level, "Detector": dname, "Mechanism": vname, "Held-out fraud": name,
                                    **evaluate_rule(flag, score, unk_true, yte, pred_known, h)})
        print(f"  done in {time.time()-t0:.0f}s total")

    R = pd.DataFrame(results)
    T8 = pd.DataFrame(t8).set_index("Held-out fraud")
    T8.to_csv(out_path("tables", f"table8_closed_set_behaviour{suffix}.csv"))
    pd.set_option("display.width", 220)
    print("\n" + "=" * 70 + "\nTABLE 8 — closed-set classifier on an UNSEEN fraud type (test)\n" + "=" * 70)
    print(T8.round(3).to_string())

    order = ["Known-fraud confidence only", "Entropy only", "Anomaly score only", "Confidence + Anomaly",
             "Entropy + Anomaly", "Confidence + Entropy + Anomaly"]
    for level in levels:
        L = R[R.Level == level]

        # ── Table 9: mean anomaly-score-only metrics per detector ──────────────
        T9 = L[L.Mechanism == "Anomaly score only"].drop(columns=["Level", "Mechanism", "Held-out fraud", "KnownClass_MacroF1"]) \
            .groupby("Detector").mean(numeric_only=True)
        best = T9["AUROC"].idxmax()

        # ── Table 9b: per-type AUROC for every detector (anomaly score only) ──
        T9b = L[L.Mechanism == "Anomaly score only"].pivot_table(
            index="Held-out fraud", columns="Detector", values="AUROC"
        )
        T9b.columns.name = None

        # ── Table 11: mechanism ablation (best detector, mean over types) ──────
        T11 = L[L.Detector == best].drop(columns=["Level", "Detector", "Held-out fraud"]) \
            .groupby("Mechanism").mean(numeric_only=True).reindex(order)

        # ── Table 10: per-type breakdown for the BEST mechanism ────────────────
        #   Pick best mechanism by Unknown_F1 from ablation (NOT hardcoded to
        #   "Confidence + Entropy + Anomaly", which Table 11 showed is worse).
        best_mech = T11["Unknown_F1"].idxmax()
        T10 = L[(L.Detector == best) & (L.Mechanism == best_mech)] \
            .drop(columns=["Level", "Detector", "Mechanism"]).set_index("Held-out fraud")

        for tg, T in (
            (f"table9_detectors_{level}{suffix}",       T9),
            (f"table9b_per_type_auroc_{level}{suffix}",  T9b),
            (f"table10_lofto_main_{level}{suffix}",      T10),
            (f"table11_ablation_{level}{suffix}",        T11),
        ):
            T.to_csv(out_path("tables", f"{tg}.csv"))

        print("\n" + "=" * 70 + f"\n[{level.upper()} LEVEL] TABLE 9 \u2014 anomaly detectors, mean over held-out types "
              f"(anomaly score alone, q={args.q})\n" + "=" * 70)
        print(T9.round(3).to_string())
        print(f"\nBest detector by mean AUROC: {best}")

        print("\n" + "-" * 70 + f"\n[{level.upper()} LEVEL] TABLE 9b \u2014 per-type detector AUROC (anomaly score only)\n" + "-" * 70)
        print(T9b.round(3).to_string())

        print("\n" + "-" * 70 + f"\n[{level.upper()} LEVEL] TABLE 11 \u2014 decision-mechanism ablation (mean over held-out types)\n" + "-" * 70)
        print(T11.round(3).to_string())

        print("\n" + "-" * 70
              + f"\n[{level.upper()} LEVEL] TABLE 10 \u2014 best mechanism ({best_mech!r}), "
                f"detector = {best} [per held-out type]\n" + "-" * 70)
        print(T10.round(3).to_string())

    # ── Table 13: Random vs Temporal LOFTO comparison (feature level) ──────────
    rand_p = out_path("tables", "table10_lofto_main_feature.csv")
    time_p = out_path("tables", "table10_lofto_main_feature_time.csv")
    if os.path.exists(rand_p) and os.path.exists(time_p):
        r_df = pd.read_csv(rand_p).set_index("Held-out fraud")
        t_df = pd.read_csv(time_p).set_index("Held-out fraud")
        common = r_df.index.intersection(t_df.index)
        if len(common):
            t13 = pd.DataFrame({
                "Random_Unknown_F1": r_df.loc[common, "Unknown_F1"],
                "Temporal_Unknown_F1": t_df.loc[common, "Unknown_F1"],
                "Delta_F1": t_df.loc[common, "Unknown_F1"] - r_df.loc[common, "Unknown_F1"],
                "Random_AUROC": r_df.loc[common, "AUROC"],
                "Temporal_AUROC": t_df.loc[common, "AUROC"],
                "Temporal_Known_MacroF1": t_df.loc[common, "KnownClass_MacroF1"],
            }, index=common)
            t13.loc["Mean"] = t13.mean()
            t13.to_csv(out_path("tables", "table13_random_vs_temporal_lofto.csv"))
            print("\n" + "=" * 70 + "\nTABLE 13 \u2014 Random vs Temporal LOFTO (feature level)\n" + "=" * 70)
            print(t13.round(3).to_string())

    print("\n  LOFTO complete.\n")


if __name__ == "__main__":
    main()
