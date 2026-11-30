"""
cascade_autoencoder.py
======================
Does adding an unsupervised autoencoder behind the main three-tower fusion classifier
catch fraud that the classifier alone misses?

Cascade (decision-level, no retraining of the classifier):
  1. Fusion classifier predicts one of 11 classes.
  2. Predicted a FRAUD class      -> final, the autoencoder is NOT consulted.
  3. Predicted Normal, P(Normal) >= tau  (confident)           -> Normal.
  4. Predicted Normal, P(Normal) <  tau  (low confidence): the autoencoder score is
     checked. If it is above the q-th percentile of Normal validation scores, the invoice
     is flagged UNKNOWN FRAUD, otherwise it stays Normal.

Scoring (no label leakage): an "Unknown" flag is not a class in the test set, so metrics
collapse to FRAUD vs NORMAL. "Fraud detected" = predicted any fraud class OR flagged
Unknown. It is correct iff the true label is one of the 10 fraud types. The same collapse
is applied to the classifier alone, so the difference is due to the autoencoder only.

Protocol: autoencoder fitted on Normal TRAIN rows; percentile threshold q and gate tau
are chosen on the VALIDATION split only; the TEST split is touched once for reporting.
Controls: (a) the same extra false alarms spent on the classifier's own uncertainty
(1 - P(Normal)) with no autoencoder, (b) the autoencoder with no confidence gate.

Run (from src/):  python cascade_autoencoder.py
"""
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import QuantileTransformer

from config import DATA_DIR, CLASS_NAMES, NUM_CLASSES, SEED, out_path
from fusion import build_meta_features, tune_offsets, adjust_probs
from lofto import Autoencoder, pct_rank
from shared_preprocessing_v2 import DatasetV2

SPLIT = "split_supplier"
TAUS = [0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999, 1.01]      # 1.01 = no confidence gate
QS = [0.95, 0.98, 0.99, 0.995]
rng = np.random.default_rng(SEED)

# ------------------------------------------------------------------ classifier probabilities
Xv, yv, idv, cols = build_meta_features("val", SPLIT)
Xt, yt, idt, _ = build_meta_features("test", SPLIT)
booster = xgb.Booster()
booster.load_model(out_path("models", f"fusion_meta_{SPLIT}.json"))
Pv = booster.predict(xgb.DMatrix(Xv, feature_names=cols))
Pt = booster.predict(xgb.DMatrix(Xt, feature_names=cols))
offsets, _ = tune_offsets(Pv, yv)                      # same val-tuned calibration as Table 2/3
Pv, Pt = adjust_probs(Pv, offsets), adjust_probs(Pt, offsets)

# ------------------------------------------------------------------ autoencoder scores
ds = DatasetV2(DATA_DIR, split_col=SPLIT)
tr, va, te = ds.graph_splits(split_col=SPLIT)
feats = ds.TABULAR_FEATURES + ds.GRAPH_FEATURES
print("test columns:", [c for c in te.columns if c not in feats][:25])
va = va.set_index("Invoice_Number").loc[idv]
te = te.set_index("Invoice_Number").loc[idt]
assert (va.label_encoded.values == yv).all() and (te.label_encoded.values == yt).all(), "row alignment broke"
trn = tr[tr.label_encoded == 0]
trn = trn.sample(min(len(trn), 120_000), random_state=SEED)
qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=SEED).fit(trn[feats].values)
ae = Autoencoder(len(feats), seed=SEED).fit(qt.transform(trn[feats].values.astype(np.float32)))
sv = ae.score(qt.transform(va[feats].values.astype(np.float32)))
st = ae.score(qt.transform(te[feats].values.astype(np.float32)))
ref = sv[yv == 0]                                      # Normal validation scores = reference
rv, rt = pct_rank(ref, sv), pct_rank(ref, st)


# ------------------------------------------------------------------ cascade + metrics
def cascade(P, r, tau, q):
    pred_n = P.argmax(1) == 0
    rescued = pred_n & (P[:, 0] < tau) & (r >= q)
    return ~pred_n | rescued, rescued                  # detected-as-fraud, rescued-by-AE


def counts(y_fraud, det):
    return dict(TP=int((det & y_fraud).sum()), FP=int((det & ~y_fraud).sum()),
                FN=int((~det & y_fraud).sum()), TN=int((~det & ~y_fraud).sum()))


def metrics(c):
    p = c["TP"] / max(c["TP"] + c["FP"], 1)
    r = c["TP"] / max(c["TP"] + c["FN"], 1)
    fpr = c["FP"] / max(c["FP"] + c["TN"], 1)
    n = sum(c.values())
    return dict(Accuracy=(c["TP"] + c["TN"]) / n, Balanced_Acc=(r + 1 - fpr) / 2, Fraud_Precision=p,
                Fraud_Recall=r, Fraud_F1=0 if p + r == 0 else 2 * p * r / (p + r), Normal_FPR=fpr)


def sweep(P, r, y):
    yf = y != 0
    rows = [dict(tau="classifier only", q="-", **metrics(counts(yf, P.argmax(1) != 0)))]
    for tau in TAUS:
        for q in QS:
            det, resc = cascade(P, r, tau, q)
            rows.append(dict(tau=tau, q=q, rescued=int(resc.sum()), **metrics(counts(yf, det))))
    return pd.DataFrame(rows)


sw_v, sw_t = sweep(Pv, rv, yv), sweep(Pt, rt, yt)
base_v = sw_v.iloc[0].Fraud_F1
cand = sw_v.iloc[1:]
best = cand.loc[cand.Fraud_F1.idxmax()]
print(f"\nvalidation: classifier-only fraud F1 = {base_v:.4f}; best cascade = {best.Fraud_F1:.4f} "
      f"at tau={best.tau}, q={best.q}")
sw_v.to_csv(out_path("tables", f"cascade_sweep_val_{SPLIT}.csv"), index=False)
sw_t.to_csv(out_path("tables", f"cascade_sweep_test_{SPLIT}.csv"), index=False)
print("validation improvement over classifier only:", "yes" if best.Fraud_F1 > base_v else "NO")
if len(sys.argv) > 2:                                  # python cascade_autoencoder.py <tau> <q>
    tau, q = float(sys.argv[1]), float(sys.argv[2]); TAG = f"_tau{tau}_q{q}"
else:
    tau, q = float(best.tau), float(best.q); TAG = "_valselected"

# ------------------------------------------------------------------ final test report
yf = yt != 0
det_b = Pt.argmax(1) != 0
det_c, resc = cascade(Pt, rt, tau, q)
cb, cc = counts(yf, det_b), counts(yf, det_c)
mb, mc = metrics(cb), metrics(cc)
add_tp, add_fp = int((resc & yf).sum()), int((resc & ~yf).sum())
pn = ~det_b
prev = (yf & pn).sum() / pn.sum()                      # fraud prevalence among rows the AE can see
inc_prec = add_tp / max(add_tp + add_fp, 1)
summary = pd.DataFrame({"Classifier only": mb, "Classifier + Autoencoder": mc}).T
summary["Added_TP"] = ["", add_tp]; summary["Added_FP"] = ["", add_fp]
summary.to_csv(out_path("tables", f"cascade_summary_{SPLIT}{TAG}.csv"))
print(f"\nTEST  tau={tau}  q={q}  (chosen on validation)")
print(summary.round(4).to_string())
print(f"incremental precision {inc_prec:.3f} vs fraud prevalence among predicted-Normal rows {prev:.4f} "
      f"-> lift {inc_prec / prev:.1f}x")

# AE ranking quality on the rows the classifier called Normal (threshold-free)
print(f"AE AUROC/AUPR (fraud vs Normal among classifier-predicted-Normal rows): "
      f"{roc_auc_score(yf[pn], st[pn]):.3f} / {average_precision_score(yf[pn], st[pn]):.3f}")
gate = pn & (Pt[:, 0] < tau)
if gate.sum() > 50 and yf[gate].any() and (~yf[gate]).any():
    print(f"  inside the gate ({gate.sum():,} rows, {yf[gate].mean():.1%} fraud): AUROC "
          f"{roc_auc_score(yf[gate], st[gate]):.3f}")

# per-class detection rate
pc = []
for k in range(1, NUM_CLASSES):
    m = yt == k
    pc.append(dict(Class=CLASS_NAMES[k], Support=int(m.sum()), Detected_classifier=det_b[m].mean(),
                   Detected_cascade=det_c[m].mean(), Gain=det_c[m].mean() - det_b[m].mean()))
pc = pd.DataFrame(pc)
pc.to_csv(out_path("tables", f"cascade_per_class_{SPLIT}{TAG}.csv"), index=False)
print("\nPer fraud class: share detected as fraud (any fraud tag or Unknown)")
print(pc.round(4).to_string(index=False))

# controls at the same number of extra false alarms
def matched(score, budget):
    """Add predicted-Normal rows in descending score until `budget` false alarms are spent."""
    idx = np.where(pn)[0]
    order = idx[np.argsort(-score[idx])]
    fp_cum = np.cumsum(~yf[order])
    cut = np.searchsorted(fp_cum, budget, side="right")
    take = order[:cut]
    return int(yf[take].sum()), int((~yf[take]).sum())

ctrl = pd.DataFrame([
    dict(Method="Cascade (gate + autoencoder)", Added_TP=add_tp, Added_FP=add_fp),
    dict(Method="Classifier uncertainty only (1-P(Normal))", **dict(zip(["Added_TP", "Added_FP"], matched(1 - Pt[:, 0], add_fp)))),
    dict(Method="Autoencoder only, no gate", **dict(zip(["Added_TP", "Added_FP"], matched(st, add_fp)))),
])
ctrl.to_csv(out_path("tables", f"cascade_controls_{SPLIT}{TAG}.csv"), index=False)
print("\nSame false-alarm budget, different ways to spend it:")
print(ctrl.to_string(index=False))

# paired cluster bootstrap over suppliers
sup_col = next((c for c in te.columns if "supplier" in c.lower() or "seller" in c.lower()), None)
if sup_col is None:
    sup = np.arange(len(te)); print("no supplier column found; bootstrapping invoices")
else:
    sup = pd.factorize(te[sup_col])[0]
def agg(det):
    df = pd.DataFrame({"s": sup, "TP": det & yf, "FP": det & ~yf, "FN": ~det & yf, "TN": ~det & ~yf})
    return df.groupby("s")[["TP", "FP", "FN", "TN"]].sum().values
Ab, Ac = agg(det_b), agg(det_c)
n = len(Ab); d = {"Fraud_Recall": [], "Fraud_F1": [], "Normal_FPR": [], "Balanced_Acc": []}
for _ in range(1000):
    pick = rng.integers(0, n, n)
    sb, sc = Ab[pick].sum(0), Ac[pick].sum(0)
    m1 = metrics(dict(zip(["TP", "FP", "FN", "TN"], sb))); m2 = metrics(dict(zip(["TP", "FP", "FN", "TN"], sc)))
    for k in d:
        d[k].append(m2[k] - m1[k])
ci = pd.DataFrame({k: [np.mean(v), *np.percentile(v, [2.5, 97.5])] for k, v in d.items()},
                  index=["Delta (mean)", "CI 2.5%", "CI 97.5%"]).T
ci.to_csv(out_path("tables", f"cascade_bootstrap_{SPLIT}{TAG}.csv"))
print(f"\nPaired bootstrap over {'suppliers' if sup_col else 'invoices'} (1000 resamples), cascade minus classifier-only")
print(ci.round(4).to_string())

