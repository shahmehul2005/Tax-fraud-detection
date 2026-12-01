# GST Fraud Detection — Multimodal Fusion & Open-Set Detection

B.Tech project, LNMIIT Jaipur. Dhruv Moolchandani, Mehul Shah, Sunidhi Avasthi.
Guide: Dr. Nirmal Kumar Sivaraman.

> **Current branch: `supervised`** — Closed-set **11-class supervised multimodal classification** (MLP + Temporal BiLSTM + Graph-Feature XGBoost + Attention Fusion).

## Repository Branches

This repository is organized into two branches covering the supervised and unsupervised phases of the project:

| Branch | Focus | Key Components | Dataset & Split |
|---|---|---|---|
| **`supervised`** *(this branch)* | Closed-set 11-class supervised fraud classification | `model1_mlp.py`, `model1_xgboost.py`, `model3_lstm.py`, `model4_gnn.py`, `model5_attention_fusion.py` | 134,754 test invoices across 11 classes (`Normal` + 10 fraud types) |
| **`unsupervised`** | Reproducible v2 pipeline + **unsupervised open-set anomaly detection** (LOFTO) | `run_all.py`, `lofto.py` (Isolation Forest, Autoencoder, Deep SVDD), `cascade_autoencoder.py`, `fusion.py`, `attention_fusion.py` | `data/data_v2.zip` (483,760 invoices; supplier-disjoint `split_supplier` and chronological `split_time`) |

Switch between branches with:

```bash
git checkout supervised      # closed-set supervised multimodal ensemble (this branch)
git checkout unsupervised    # reproducible v2 pipeline & unsupervised LOFTO open-set study
```

---

## Work on This Branch (`supervised`)

This branch implements the **11-class supervised fraud typology detection system** on GST invoice ledger data. It combines three modality-specific towers (tabular, temporal sequence, and graph topology) and fuses their predicted class probabilities with a learned meta-classifier.

### Fraud Typologies (11 Classes)

| Class Label | Description |
|---|---|
| `F1_Fake_Invoice` | Completely fabricated invoices |
| `F2_Inflated_Value` | Real transactions with artificially inflated amounts |
| `F3_Circular_Trading` | Transactions forming closed-loop chains |
| `F4_HSN_Mismatch` | Wrong HSN commodity code used |
| `F5_Duplicate_Invoice` | Same invoice filed multiple times |
| `F6_Fake_GSTIN` | Transactions with non-existent/fake GSTINs |
| `F7_Round_Amount` | Suspicious round-figure invoice amounts |
| `F8_Excessive_Discount` | Abnormally large discounts to reduce taxable value |
| `F9_GST_Mismatch` | GST rate applied doesn't match commodity HSN code |
| `Normal` | Legitimate transaction |
| `Temporal_Hit_and_Run` | Supplier registers, files inflated returns, then disappears |

### Architecture Design

1. **Tower 1 — Tabular MLP (`src/model1_mlp.py`)**: Graph-augmented tabular PyTorch MLP trained with SMOTE and class weighting to handle extreme class imbalance (alongside a tabular XGBoost baseline in `src/model1_xgboost.py`).
2. **Tower 2 — Temporal BiLSTM (`src/model3_lstm.py`)**: Bidirectional LSTM with attention over time-ordered supplier invoice sequences to detect sequential patterns such as `Temporal_Hit_and_Run` and repeated circular trading.
3. **Tower 3 — Structural GNN Proxy (`src/model4_gnn.py`)**: Structural and spectral graph features (PageRank, HITS, Katz, Betweenness) combined with XGBoost to model multi-hop trade network structure.
4. **Attention Fusion (`src/model5_attention_fusion.py`)**: Meta-XGBoost classifier that combines tower probabilities and learns class-conditioned trust across modalities.

### Results (`supervised` test set: 134,754 invoices)

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| Tower 1: Tabular MLP | 49.63% | 34.51% | 56.68% |
| Tower 2: Temporal BiLSTM (seq-level) | 92.13% | 32.41% | 92.93% |
| Tower 3: Graph Features + XGBoost | 85.90% | 52.47% | 85.42% |
| **Attention Fusion (`model5`)** | **86.08%** | **52.63%** | **85.67%** |

Strong per-class F1 scores from Attention Fusion include `Normal` (96.54%), `F7_Round_Amount` (86.66%), `F4_HSN_Mismatch` (86.11%), `F8_Excessive_Discount` (85.60%), `F2_Inflated_Value` (79.57%), and `F3_Circular_Trading` (76.64%). See `outputs/model5_fusion_classification_report.txt` and `outputs/*.png` for full per-class reports and confusion matrices.

### Installation & Usage (`supervised`)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place the CSV ledger and label files under `data/` and run the pipeline in sequence (towers 1, 3, and 4 must finish before fusion):
   ```bash
   python src/model1_mlp.py
   python src/model3_lstm.py
   python src/model4_gnn.py
   python src/model5_attention_fusion.py
   ```
   Optional utilities: `src/model1_xgboost.py`, `src/extract_mlp_train_probs.py`, and `src/fast_replot_metrics.py`.

### Repository Structure (`supervised`)

```text
├── src/
│   ├── shared_preprocessing.py       # Feature engineering & label encoding
│   ├── model1_mlp.py                 # Tower 1: Tabular PyTorch MLP
│   ├── model1_xgboost.py             # Tabular XGBoost baseline
│   ├── model3_lstm.py                # Tower 2: Bidirectional LSTM with attention
│   ├── model4_gnn.py                 # Tower 3: Structural GNN proxy (XGBoost)
│   ├── model5_attention_fusion.py    # Meta-classifier fusion
│   ├── extract_mlp_train_probs.py    # Utility to extract MLP train probabilities
│   └── fast_replot_metrics.py        # Replot confusion matrices and heatmaps
├── outputs/                          # Saved classification reports (.txt) and plots (.png)
├── implementation_plan.md            # Detailed v1 architecture documentation
├── requirements.txt
└── README.md
```

---

## Summary of the Other Branch (`unsupervised`)

The `unsupervised` branch contains the end-to-end **reproducible v2 pipeline** (`run_all.py`, `data/data_v2.zip` with 483,760 invoices) covering both supplier-disjoint (`split_supplier`) and chronological (`split_time`) evaluation, 4-source supervised fusion (`Score fusion` Macro F1 **0.879**, `Attention fusion` Macro F1 **0.840**), and the **unsupervised open-set Leave-One-Fraud-Type-Out (LOFTO)** study (`src/lofto.py`, `src/cascade_autoencoder.py`, `src/detector_training_logs.py`) using **Isolation Forest**, **Autoencoder**, and **Deep SVDD** fitted on Normal validation rows (feature-level Autoencoder LOFTO AUROC **0.786**). See the `README.md` on the `unsupervised` branch for full reproduction commands and tables.
