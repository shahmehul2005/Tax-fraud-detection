"""
detector_training_logs.py
=========================
lofto.py never logs the training of the three anomaly detectors. This script re-runs the SAME
fits (feature level, Normal validation rows, quantile-transformed inputs, seed 42, same
hyper-parameters, classes imported from lofto.py) with logging switched on, then scores the
test split. Output: console + outputs/detector_training_log.txt

Run (from src/):  python detector_training_logs.py
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

from config import DATA_DIR, SEED, CLASS_NAMES, out_path
from shared_preprocessing_v2 import DatasetV2
from lofto import Autoencoder, DeepSVDD, IForest, pct_rank

LINES = []
def log(s=""):
    print(s); LINES.append(str(s))

ds = DatasetV2(DATA_DIR, split_col="split_supplier")
tr, va, te = ds.graph_splits(split_col="split_supplier")
feats = ds.TABULAR_FEATURES + ds.GRAPH_FEATURES
Xva, yva = va[feats].values.astype(np.float32), va.label_encoded.values
Xte, yte = te[feats].values.astype(np.float32), te.label_encoded.values
Rref = Xva[yva == 0]
qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=SEED).fit(Rref)
Sref, Ste = qt.transform(Rref), qt.transform(Xte)
log(f"reference set: {len(Rref):,} Normal validation rows x {Rref.shape[1]} features; test: {len(Xte):,} rows")

# ------------------------------------------------------------------ Autoencoder
log("\n" + "=" * 70 + "\nAUTOENCODER (sklearn MLPRegressor)\n" + "=" * 70)
ae = Autoencoder(Rref.shape[1], seed=SEED)
m = ae.m
log(f"hidden_layer_sizes={m.hidden_layer_sizes}  activation={m.activation}  solver={m.solver}  "
    f"lr={m.learning_rate_init}  batch={m.batch_size}  max_iter={m.max_iter}  L2 alpha={m.alpha}  "
    f"tol={m.tol}  n_iter_no_change={m.n_iter_no_change}")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    ae.fit(Sref)
shapes = [c.shape for c in m.coefs_]
log(f"weight matrices: {shapes}  ->  layers 52-{'-'.join(str(s[1]) for s in shapes[:-1])}-52")
log(f"parameters: {sum(c.size for c in m.coefs_) + sum(b.size for b in m.intercepts_):,}")
log(f"iterations run: {m.n_iter_} of {m.max_iter};  stopped by: "
    f"{'max_iter reached (' + str(len(w)) + ' convergence warning)' if w else 'tolerance (loss stopped improving)'}")
lc = m.loss_curve_
log("loss per iteration (sklearn: 0.5 * mean squared error + L2 term):")
for i in range(0, len(lc), max(1, len(lc) // 10)):
    log(f"  iter {i + 1:3d}  loss {lc[i]:.5f}")
log(f"  iter {len(lc):3d}  loss {lc[-1]:.5f}  (final)")
s_ae_ref, s_ae_te = ae.score(Sref), ae.score(Ste)

# ------------------------------------------------------------------ Deep SVDD
log("\n" + "=" * 70 + "\nDEEP SVDD (numpy, bias-free)\n" + "=" * 70)
class LoggedSVDD(DeepSVDD):
    """Identical to lofto.DeepSVDD.fit, plus a per-epoch objective log."""
    def fit(self, Z):
        rng = np.random.default_rng(self.seed)
        self.W1 = rng.normal(0, 1 / np.sqrt(self.dim), (self.dim, self.hidden))
        self.W2 = rng.normal(0, 1 / np.sqrt(self.hidden), (self.hidden, self.out))
        c = self._fwd(Z[:20000])[1].mean(0)
        small = np.abs(c) < 0.1
        log(f"centre c: {self.out} dims, {int(small.sum())} coordinates were near 0 and pushed to +/-0.1; "
            f"|c| = {np.linalg.norm(c):.3f}")
        c[small] = np.where(c[small] < 0, -0.1, 0.1)
        self.c = c
        params = [self.W1, self.W2]
        m_ = [np.zeros_like(p) for p in params]; v_ = [np.zeros_like(p) for p in params]
        t = 0
        log(f"epoch   0  objective (mean squared distance to c) {self.score(Z).mean():.4f}")
        for ep in range(1, self.epochs + 1):
            order = rng.permutation(len(Z))
            for i in range(0, len(Z), self.batch):
                xb = Z[order[i:i + self.batch]]
                h, z = self._fwd(xb)
                dz = 2.0 * (z - self.c) / len(xb)
                grads = [xb.T @ ((dz @ self.W2.T) * (h > 0)) + self.wd * self.W1,
                         h.T @ dz + self.wd * self.W2]
                t += 1
                for k, (p, g) in enumerate(zip(params, grads)):
                    m_[k] = 0.9 * m_[k] + 0.1 * g
                    v_[k] = 0.999 * v_[k] + 0.001 * g * g
                    p -= self.lr * (m_[k] / (1 - 0.9 ** t)) / (np.sqrt(v_[k] / (1 - 0.999 ** t)) + 1e-8)
            if ep in (1, 2, 3, 5, 10, 15, 20, self.epochs):
                log(f"epoch {ep:3d}  objective {self.score(Z).mean():.4f}")
        return self
sv = LoggedSVDD(Rref.shape[1], seed=SEED)
log(f"architecture: {sv.dim} -> {sv.hidden} (ReLU) -> {sv.out}, no bias terms; "
    f"parameters: {sv.dim * sv.hidden + sv.hidden * sv.out:,}; epochs={sv.epochs}, batch={sv.batch}, "
    f"Adam lr={sv.lr}, weight decay={sv.wd}")
sv.fit(Sref)
s_sv_ref, s_sv_te = sv.score(Sref), sv.score(Ste)

# ------------------------------------------------------------------ Isolation Forest
log("\n" + "=" * 70 + "\nISOLATION FOREST (sklearn)\n" + "=" * 70)
iso = IForest(Rref.shape[1], seed=SEED).fit(Rref)       # raw features, as in lofto.py
im = iso.m
depths = np.array([e.tree_.max_depth for e in im.estimators_])
nodes = np.array([e.tree_.node_count for e in im.estimators_])
log(f"n_estimators={im.n_estimators}  max_samples={im.max_samples_}  max_features={im.max_features}  "
    f"depth limit per tree=ceil(log2({im.max_samples_}))={int(np.ceil(np.log2(im.max_samples_)))}")
log(f"trees built: depth mean {depths.mean():.1f} (min {depths.min()}, max {depths.max()}); "
    f"nodes per tree mean {nodes.mean():.0f}")
s_if_ref, s_if_te = iso.score(Rref), iso.score(Xte)

# ------------------------------------------------------------------ score distributions + test flags
Q = 0.95
log("\n" + "=" * 70 + f"\nSCORES AND FLAGS (threshold = {Q:.0%} percentile of Normal validation scores)\n" + "=" * 70)
rows = []
for name, sref, ste in [("Autoencoder", s_ae_ref, s_ae_te), ("Deep SVDD", s_sv_ref, s_sv_te),
                        ("Isolation Forest", s_if_ref, s_if_te)]:
    thr = np.quantile(sref, Q)
    q = np.quantile(sref, [0.5, 0.9, 0.95, 0.99])
    log(f"{name:17s} Normal-val score quantiles  50%={q[0]:.4f}  90%={q[1]:.4f}  95%={q[2]:.4f}  99%={q[3]:.4f}")
    flag = pct_rank(sref, ste) >= Q
    r = {"Detector": name}
    for k in range(len(CLASS_NAMES)):
        r[CLASS_NAMES[k]] = flag[yte == k].mean()
    rows.append(r)
flags = pd.DataFrame(rows).set_index("Detector").T
flags.index = [c.replace("_", " ") for c in flags.index]
log("\nShare of TEST rows flagged as anomalous, by true class (Normal row = false-alarm rate):")
log((flags * 100).round(1).to_string())
open(out_path("detector_training_log.txt"), "w", encoding="utf-8").write("\n".join(LINES))
log("\nsaved outputs/detector_training_log.txt")
