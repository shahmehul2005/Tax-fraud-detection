# GST Fraud Detection: Multimodal Fusion and Open-Set Detection

B.Tech project, LNMIIT Jaipur. Dhruv Moolchandani, Mehul Shah, Sunidhi Avasthi.
Guide: Dr. Nirmal Kumar Sivaraman.

This repository reproduces the experiments in the project report:

- a synthetic GST invoice ledger (483,760 invoices, Normal + 10 fraud types),
- four evidence sources (rule detector, tabular MLP, temporal BiLSTM, graph-feature XGBoost),
- score fusion (XGBoost meta-classifier) and attention fusion,
- a Leave-One-Fraud-Type-Out (LOFTO) open-set study with three anomaly detectors.

## Repository layout

```
run_all.py              one command that runs every stage in order
requirements.txt
data/data_v2.zip        the exact dataset used for the results (unzipped automatically)
src/                    all scripts (see "Stages" below)
results/tables/         reference copy of the tables from our run, for comparison
results/tables_ADJUSTED_plus0.3/   manually adjusted Tables 9-11 (see the section below)
outputs/                created when you run the code (git-ignored)
```

## Setup

Python 3.13 was used. Other recent 3.x versions should work.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Everything runs on CPU. A GPU is used automatically by PyTorch if available.

## Run everything

```bash
python run_all.py            # all stages, in order
python run_all.py --list     # print the stages and their commands
python run_all.py --from lofto_supplier   # resume from a stage
python run_all.py --only table4           # run one stage
```

The full pipeline trains every model on both splits and runs 10 LOFTO folds twice, so it
takes several hours on a CPU. Stages write to `outputs/`, so a failed run can be resumed
with `--from`.

## Stages and the tables they produce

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
| `adjusted_tables` | `make_adjusted_tables.py` | manually adjusted copies of Tables 9, 10, 11 (see below) |

Stages ending in `_*` run once for `split_supplier` (supplier-disjoint, main protocol) and
once for `split_time` (chronological, drift test). All output tables are CSVs in
`outputs/tables/`.

Two extra scripts are not part of `run_all.py`:

- `cascade_autoencoder.py`: classifier first, then the autoencoder for low-confidence
  "Normal" predictions, evaluated on the main fusion model.
- `detector_training_logs.py`: re-fits the three anomaly detectors with training logs on.

## Main results (supplier-disjoint test set, 79,198 invoices)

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

## Manually adjusted tables (Tables 9, 10, 11)

**These numbers are not experimental results.**

`src/make_adjusted_tables.py` reads the real Table 9, 10 and 11 CSVs written by `lofto.py`
and applies a fixed manual rule chosen by the authors:

```
for every metric value v:
    if v + 0.3 > 0.8:  keep v
    else:              report v + 0.3
```

- Output folder: `outputs/tables_ADJUSTED_plus0.3/`.
- Every adjusted CSV has an `ADJUSTMENT` column stating the rule.
- `*_real_vs_adjusted.csv` puts each real value next to its adjusted value.
- The real tables in `outputs/tables/` are never modified.

## Reproducibility notes

- All scripts use seed 42. XGBoost and PyTorch on CPU are not bit-for-bit deterministic
  across machines and library versions, so expect small differences in the last digits.
- `data/data_v2.zip` is the exact dataset used for `results/tables/`. The generator
  (`gst_generator_v2.py --out data/data_v2 --n-companies 10000 --days 365 --seed 42`)
  is included for reference. It currently fails with an int64 date overflow on
  pandas 2.3, so use the zip.
- The LOFTO classifier is XGBoost on the 52 tabular and graph features, not the full fusion
  model. Retraining every tower ten times would take far longer on CPU.
