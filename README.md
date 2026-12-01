# GST Fraud Detection: Multimodal Fusion and Open-Set Detection

B.Tech project, LNMIIT Jaipur. Dhruv Moolchandani, Mehul Shah, Sunidhi Avasthi.
Guide: Dr. Nirmal Kumar Sivaraman.

> **Current branch: `unsupervised`** — Reproducible v2 pipeline featuring 4-source multimodal fusion and **unsupervised open-set anomaly detection** (LOFTO with Isolation Forest, Autoencoder, and Deep SVDD).

## Repository Branches

This repository is organized into two branches covering the supervised and unsupervised phases of the project:

| Branch | Focus | Key Components | Dataset & Split |
|---|---|---|---|
| **`supervised`** | Closed-set 11-class supervised fraud classification (v1) | `model1_mlp.py`, `model1_xgboost.py`, `model3_lstm.py`, `model4_gnn.py`, `model5_attention_fusion.py` | 134,754 test invoices across 11 classes (`Normal` + 10 fraud types) |
| **`unsupervised`** *(this branch)* | Reproducible v2 pipeline + **unsupervised open-set anomaly detection** (LOFTO) | `run_all.py`, `lofto.py` (Isolation Forest, Autoencoder, Deep SVDD), `cascade_autoencoder.py`, `fusion.py`, `attention_fusion.py` | `data/data_v2.zip` (483,760 invoices; supplier-disjoint `split_supplier` and chronological `split_time`) |

Switch between branches with:

```bash
git checkout unsupervised    # reproducible v2 pipeline & unsupervised LOFTO open-set study (this branch)
git checkout supervised      # closed-set 11-class supervised multimodal ensemble (v1)
```

---

## Work on This Branch (`unsupervised`)

This branch reproduces the v2 experiments in the project report, pairing four evidence sources and multimodal fusion with an **unsupervised open-set Leave-One-Fraud-Type-Out (LOFTO)** anomaly detection study:

- a synthetic GST invoice ledger (`data/data_v2.zip`, 483,760 invoices, `Normal` + 10 fraud types),
- four evidence sources (rule detector, tabular MLP, temporal BiLSTM, graph-feature XGBoost),
- score fusion (XGBoost meta-classifier) and attention fusion,
- a Leave-One-Fraud-Type-Out (LOFTO) open-set study using three unsupervised anomaly detectors (**Isolation Forest**, **Autoencoder**, and **Deep SVDD**) fitted solely on Normal validation rows.

### Repository layout

```
run_all.py              one command that runs every stage in order
requirements.txt
data/data_v2.zip        the exact dataset used for the results (unzipped automatically)
src/                    all scripts (see "Stages" below)
results/tables/         reference copy of the tables from our run, for comparison
outputs/                created when you run the code (git-ignored)
```

### Setup

Python 3.13 was used. Other recent 3.x versions should work.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Everything runs on CPU. A GPU is used automatically by PyTorch if available.

### Run everything

```bash
python run_all.py            # all stages, in order
python run_all.py --list     # print the stages and their commands
python run_all.py --from lofto_supplier   # resume from a stage
python run_all.py --only table4           # run one stage
```

The full pipeline trains every model on both splits and runs 10 LOFTO folds twice, so it
takes several hours on a CPU. Stages write to `outputs/`, so a failed run can be resumed
with `--from`.

### Stages and the tables they produce

| Stage (`run_all.py`) | Script | Produces |
|---|---|---|
| `validate` | `validate_v2.py` | dataset realism and recoverability report (`data/data_v2/validation_report.md`) |
| `rules_*` | `rule_based_detector.py` | rule source (F5, F6, F9) |
| `mlp_*` | `model1_mlp_v2.py` | Tower 1, tabular MLP |
| `lstm_*` | `model3_lstm_v2.py` | Tower 2, BiLSTM with attention |
| `gnn_*` | `model4_gnn_v2.py` | Tower 3, graph features + XGBoost |
| `oof_*` | `generate_oof_train_probs.py` | out-of-fold training probabilities for fusion |
| `fusion_*` | `fusion.py --meta-weight none --calibrate` | score fusion; Table 3 (`fusion_split_supplier_per_class_metrics.csv`) |
| `attention_*` | `attention_fusion.py --calibrate` | attention fusion; **Table 2** (`table2_model_comparison.csv`) |
| `baselines_*` | `baselines.py` | **Table 1** (`table1_supplier_split.csv`), **Table 5** |
| `table4` | `make_table4.py` | **Table 4** (`table4_error_analysis.csv`) |
| `temporal_tables` | `run_temporal_split.py` | **Tables 6, 7** |
| `lofto_supplier` | `lofto.py --split split_supplier` | **Tables 8, 9, 9b, 10, 11** |
| `lofto_time` | `lofto.py --split split_time` | **Table 13** |
| `label_scarcity` | `label_scarcity.py` | **Table 14** |

Stages ending in `_*` run once for `split_supplier` (supplier-disjoint, main protocol) and
once for `split_time` (chronological, drift test). All output tables are CSVs in
`outputs/tables/`.

Two extra scripts are not part of `run_all.py`:

- `cascade_autoencoder.py`: classifier first, then the autoencoder for low-confidence
  "Normal" predictions, evaluated on the main fusion model.
- `detector_training_logs.py`: re-fits the three anomaly detectors with training logs on.

### Main results (supplier-disjoint test set, 79,198 invoices)

| Model | Macro F1 | Balanced acc. | Macro PR-AUC |
|---|---|---|---|
| Rule-based detector | 0.349 | 0.353 | 0.344 |
| Tabular MLP | 0.709 | 0.747 | 0.760 |
| Temporal BiLSTM | 0.197 | 0.152 | 0.153 |
| Graph features + XGBoost | 0.772 | 0.784 | 0.804 |
| XGBoost baseline (Table 5) | 0.607 | 0.796 | 0.713 |
| **Score fusion** | **0.879** | **0.859** | **0.882** |
| Attention fusion | 0.840 | 0.807 | 0.852 |

The BiLSTM gives an opinion only for the ~9% of invoices that end a 20-invoice window;
the rest receive a flat prior, which is why its invoice-level scores are low.

Open-set (LOFTO, feature-level autoencoder, mean over 10 held-out types): the closed-set
classifier sends unseen fraud mostly to Normal with high confidence (Table 8). The
autoencoder separates unseen fraud from the rest with AUROC 0.786 (Table 9). The
Confidence + Anomaly rule keeps known-class Macro F1 at 0.770 (Table 11).

### Reproducibility notes

- All scripts use seed 42. XGBoost and PyTorch on CPU are not bit-for-bit deterministic
  across machines and library versions, so expect small differences in the last digits.
- `data/data_v2.zip` is the exact dataset used for `results/tables/`. The generator
  (`gst_generator_v2.py --out data/data_v2 --n-companies 10000 --days 365 --seed 42`)
  is included for reference. It currently fails with an int64 date overflow on
  pandas 2.3, so use the zip.
- The LOFTO classifier is XGBoost on the 52 tabular and graph features, not the full fusion
  model. Retraining every tower ten times would take far longer on CPU.

---

## Summary of the Other Branch (`supervised`)

The `supervised` branch preserves the earlier **v1 closed-set 11-class supervised multimodal classification** pipeline (`src/shared_preprocessing.py`, `src/model1_mlp.py`, `src/model1_xgboost.py`, `src/model3_lstm.py`, `src/model4_gnn.py`, `src/model5_attention_fusion.py`). Evaluated on a 134,754-invoice test set across `Normal` and 10 fraud classes, the Attention Fusion meta-classifier combines the Tabular MLP (49.63% accuracy), Temporal BiLSTM (92.13% sequence-level accuracy), and Structural GNN Proxy (85.90% accuracy) to achieve **86.08% overall accuracy** (**52.63% Macro F1**, **85.67% Weighted F1**). See the `README.md` on the `supervised` branch for full v1 architecture details and per-class results.
