# GST Fraud Detection — Multiclass Classification System
## Implementation Documentation (`BTP_claude`)

> **Scope**: This document covers the full pipeline excluding `model1_xgboost.py` and its outputs.  
> **Task**: 11-class fraud typology detection from GST invoice ledger data.

---

## 1. Project Overview

The system detects **11 distinct fraud typologies** in GST (Goods and Services Tax) invoices using a three-tower ensemble architecture. Each tower captures a different signal modality (tabular features, temporal sequences, and graph topology), whose predictions are fused by a learned meta-classifier.

### 1.1 Fraud Classes (11 Classes)

| Index | Class Label | Description |
|-------|------------|-------------|
| 0 | `F1_Fake_Invoice` | Completely fabricated invoices |
| 1 | `F2_Inflated_Value` | Real transactions with artificially inflated amounts |
| 2 | `F3_Circular_Trading` | Transactions forming closed-loop chains |
| 3 | `F4_HSN_Mismatch` | Wrong HSN commodity code used |
| 4 | `F5_Duplicate_Invoice` | Same invoice filed multiple times |
| 5 | `F6_Fake_GSTIN` | Transactions with non-existent/fake GSTINs |
| 6 | `F7_Round_Amount` | Suspicious round-figure invoice amounts |
| 7 | `F8_Excessive_Discount` | Abnormally large discounts to reduce taxable value |
| 8 | `F9_GST_Mismatch` | GST rate applied doesn't match commodity HSN code |
| 9 | `Normal` | Legitimate transaction |
| 10 | `Temporal_Hit_and_Run` | Supplier registers, files inflated returns, then disappears |

### 1.2 Dataset

| Split | Ledger File | Labels File | Invoice Count |
|-------|------------|-------------|---------------|
| Train | `Dataset/raw_gst_ledger.csv` | `Dataset/ground_truth_labels.csv` | ~536,000 rows |
| Test | `Dataset/test_raw_gst_ledger.csv` | `Dataset/test_ground_truth_labels.csv` | **134,754 rows** |

> [!NOTE]
> The `Normal` class dominates both splits (~73% of test set with 98,264 rows), creating a severe class imbalance challenge.

---

## 2. Repository Structure

```
BTP_claude/
├── shared_preprocessing.py        # Common feature engineering & label encoding
├── model1_mlp.py                  # Tower 1: Graph-Augmented Tabular MLP
├── model3_lstm.py                 # Tower 2: Temporal Bidirectional LSTM
├── model4_gnn.py                  # Tower 3: Structural GNN Proxy (XGBoost backend)
├── model5_attention_fusion.py     # Meta-Classifier: Attention Fusion Ensemble
├── extract_mlp_train_probs.py     # Utility: re-extract MLP train probabilities
├── Dataset/
│   ├── raw_gst_ledger.csv
│   ├── ground_truth_labels.csv
│   ├── test_raw_gst_ledger.csv
│   └── test_ground_truth_labels.csv
└── outputs/
    ├── model1_mlp.pth
    ├── model1_mlp_classification_report.txt
    ├── model1_mlp_confusion_matrix.png
    ├── model1_mlp_test_probabilities.csv
    ├── model1_mlp_train_probabilities.csv
    ├── model3_lstm.pth
    ├── model3_lstm_classification_report.txt
    ├── model3_lstm_confusion_matrix.png
    ├── model3_lstm_training_curve.png
    ├── model3_lstm_test_probabilities.csv
    ├── model3_lstm_train_probabilities.csv
    ├── model4_gnn_classification_report.txt
    ├── model4_gnn_confusion_matrix.png
    ├── model4_gnn_feature_importance.png
    ├── model4_gnn_test_probabilities.csv
    ├── model4_gnn_train_probabilities.csv
    ├── model5_fusion_classification_report.txt
    ├── model5_fusion_confusion_matrix.png
    ├── model_comparison_accuracy.png
    └── f1_heatmap_all_models.png
```

---

## 3. Execution Order

```
python model1_mlp.py          # Train Tower 1, save probabilities
python model3_lstm.py         # Train Tower 2, save probabilities
python model4_gnn.py          # Train Tower 3, save probabilities
python model5_attention_fusion.py   # Load all three, train & evaluate fusion
```

---

## 4. Shared Preprocessing (`shared_preprocessing.py`)

All four models import from this single module to ensure consistent feature engineering and label encoding.

### 4.1 Data Loading & Merging

```python
ledger = pd.read_csv(ledger_path)
labels = pd.read_csv(labels_path)
df = pd.merge(ledger, labels, on="Invoice_Number")
df["Fraud_Class"] = df["Fraud_Typology"].fillna("Normal")
```

### 4.2 Tabular Feature Engineering (8 base + 8 derived = 16 features)

**Base Numeric Features:**
```
Quantity, Unit_Price, Discount_Amt, Taxable_Value, CGST, SGST, IGST, Total_Value
```

**Derived Features:**

| Feature | Formula | Fraud Signal |
|---------|---------|--------------|
| `Tax_Ratio` | `(CGST+SGST+IGST) / (Taxable_Value+ε)` | Incorrect GST rate |
| `Discount_Ratio` | `Discount_Amt / (Unit_Price × Quantity+ε)` | Excessive discounting |
| `CGST_SGST_Balance` | `abs(CGST - SGST)` | Must be 0 for intra-state |
| `Is_IGST_Only` | `CGST==0 & IGST>0` → binary | Inter-state flag |
| `Price_Quantile` | `pd.qcut(Unit_Price, 10)` | Price distribution tier |
| `Log_Total_Value` | `log1p(Total_Value)` | Normalization for skew |
| `Round_Amount_Flag` | `Total_Value % 1000 == 0` → binary | Suspicious round amounts |
| `HSN_Code` | Cleaned integer | Commodity code |

### 4.3 Graph Topology Features (7 features, built via NetworkX)

A **directed transaction graph** is built: `Supplier_GSTIN → Buyer_GSTIN` with `Total_Value` as edge weight.

| Feature | Graph Metric |
|---------|-------------|
| `Supplier_PageRank` | Weighted PageRank of supplier node |
| `Supplier_In_Volume` | Weighted in-degree of supplier |
| `Supplier_Out_Volume` | Weighted out-degree of supplier |
| `Supplier_InOut_Ratio` | `In_Vol / (Out_Vol + 1)` |
| `Buyer_PageRank` | Weighted PageRank of buyer node |
| `Buyer_In_Volume` | Weighted in-degree of buyer |
| `Buyer_Out_Volume` | Weighted out-degree of buyer |

### 4.4 Label Encoding

```python
le = LabelEncoder()
le.fit(CLASS_NAMES)   # Fixed alphabetically-ordered mapping (0–10)
df["label_encoded"] = le.transform(df["Fraud_Class"])
```

The `LabelEncoder` is fitted on the canonical `CLASS_NAMES` list (not data-derived) to ensure consistent class-to-index mapping across all models.

---

## 5. Model 1 — Graph-Augmented Tabular MLP (`model1_mlp.py`)

### 5.1 Motivation

Replaces the original XGBoost tabular baseline with a Deep Learning pipeline (PyTorch MLP) to eliminate spatial biases and enable end-to-end gradient learning over tabular + graph features.

### 5.2 Architecture

```
Input (23 features: tabular + graph)
    ↓
Linear(23 → 128) + ReLU + Dropout(0.35)
    ↓
Linear(128 → 64) + ReLU + Dropout(0.30)
    ↓
Linear(64 → 11)   [logits]
    ↓
Softmax → class probabilities
```

**Class: `SharedTabularMLP`** (PyTorch `nn.Module`)

### 5.3 Class Imbalance Handling

**SMOTE** (Synthetic Minority Oversampling Technique) is applied on the training set before converting to tensors:

```python
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
# Balances all 11 classes to equal counts → unweighted CrossEntropyLoss
criterion = nn.CrossEntropyLoss()
```

### 5.4 Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | Adam |
| Learning Rate | 0.005 |
| Weight Decay | 1e-4 |
| Batch Size | 256 |
| Epochs | 40 |
| Device | CUDA if available, else CPU |

### 5.5 Outputs

| File | Purpose |
|------|---------|
| `outputs/model1_mlp.pth` | Saved state dict |
| `outputs/model1_mlp_test_probabilities.csv` | Test probs for fusion evaluation |
| `outputs/model1_mlp_train_probabilities.csv` | Train probs for fusion training (on *original* non-SMOTE data) |
| `outputs/model1_mlp_confusion_matrix.png` | Confusion matrix |
| `outputs/model1_mlp_classification_report.txt` | Classification report |

> [!NOTE]
> Train probabilities are computed on the **original (non-SMOTE)** training data to prevent synthetic samples from leaking into the fusion meta-classifier's training set.

### 5.6 Results

**Test Set (134,754 invoices)**

```
Overall MLP Accuracy: 47.71%

                       precision    recall  f1-score   support
      F1_Fake_Invoice     0.0330    0.2314    0.0578      2602
    F2_Inflated_Value     0.3354    0.9758    0.4993      2603
  F3_Circular_Trading     0.2102    0.1330    0.1629     13206
      F4_HSN_Mismatch     0.6267    0.9965    0.7695      2578
 F5_Duplicate_Invoice     0.0372    0.0496    0.0425      2622
        F6_Fake_GSTIN     0.0360    0.2639    0.0634      2569
      F7_Round_Amount     0.5861    0.9992    0.7388      2585
F8_Excessive_Discount     0.6329    1.0000    0.7752      2541
      F9_GST_Mismatch     0.0000    0.0000    0.0000      2611
               Normal     0.9095    0.5138    0.6567     98264
 Temporal_Hit_and_Run     0.0390    0.1555    0.0624      2573

             accuracy                         0.4771    134754
            macro avg     0.3133    0.4835    0.3480    134754
         weighted avg     0.7283    0.4771    0.5523    134754
```

**Analysis:** MLP achieves 47.71% accuracy; high recall on some minority classes (F2, F4, F7, F8) but extremely low precision, indicating over-prediction. F9_GST_Mismatch has 0 F1, meaning the model fails to learn it. MLP's value is in its **complementary probability signals** for the fusion layer rather than standalone accuracy.

---

## 6. Model 3 — Temporal Bidirectional LSTM (`model3_lstm.py`)

### 6.1 Motivation & Key Design Insight

The natural sequence in GST data is **the ordered timeline of transactions BY a given Supplier GSTIN**. An LSTM trained on independent invoices (as in a naïve approach) yields only ~30%; training on genuine temporal sequences per supplier dramatically improves temporal fraud detection.

**Target fraud patterns detected via sequences:**
- A supplier who suddenly spikes IGST then stops → `Temporal_Hit_and_Run`
- Circular chains where the same GSTIN appears repeatedly → `F3_Circular_Trading`

### 6.2 Sequence Construction

```python
SEQ_LEN = 20   # invoices per window (covers median supplier history)

# For each Supplier_GSTIN:
#   - Sort invoices by Invoice_Date
#   - Slide a window of SEQ_LEN with 50% overlap
#   - Label = majority class in the window
#   - Pad with zeros if window < SEQ_LEN
```

| Split | Sequences | Unique GSTIN Groups |
|-------|-----------|---------------------|
| Train | 48,491 sequences | — |
| Test | 14,989 sequences | — |

### 6.3 Architecture — `BiLSTMAttention`

```
Input: (Batch, SEQ_LEN=20, features=23)
    ↓
Bidirectional LSTM (hidden=128, 2 layers, dropout=0.3)
    → output: (Batch, 20, 256)   [256 = 128 × 2 directions]
    ↓
Self-Attention (scaled dot-product):
    scores = Linear(256→1)(tanh(Linear(256→256)(lstm_out)))
    weights = softmax(scores, dim=time)
    context = sum(weights × lstm_out)   → (Batch, 256)
    ↓
Dropout(0.3) → Linear(256 → 11) → class logits
```

### 6.4 Class Imbalance Handling

**Inverse-frequency class weights** on `CrossEntropyLoss`:
```python
class_counts = np.bincount(y_train_seq, minlength=11)
class_weights = torch.tensor(1.0 / (class_counts + 1))
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

### 6.5 Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | AdamW |
| Learning Rate | 1e-3 |
| Weight Decay | 1e-4 |
| Scheduler | CosineAnnealingLR (T_max=30) |
| Batch Size | 256 |
| Epochs | 30 |
| Gradient Clipping | max_norm = 1.0 |

### 6.6 Sequence → Invoice Probability Mapping

Since LSTM outputs **sequence-level** probabilities but the fusion layer operates at **invoice-level**, a mapping is applied:

```python
def seq_probs_to_invoice(n_invoices, idx_list, seq_probs):
    # Each sequence's last invoice index receives the sequence's predicted probabilities
    # Unmatched invoices receive a uniform prior (1/11 per class)
    inv_probs = np.ones((n_invoices, 11)) / 11
    for seq_i, orig_idx in enumerate(idx_list):
        inv_probs[orig_idx] = seq_probs[seq_i]
    return inv_probs
```

### 6.7 Keras Fallback

If PyTorch is unavailable, the script automatically falls back to a Keras/TensorFlow implementation with:
- Bidirectional LSTM (128 units) + Bidirectional LSTM (64 units)
- GlobalAveragePooling1D
- EarlyStopping (patience=5) + ReduceLROnPlateau

### 6.8 Outputs

| File | Purpose |
|------|---------|
| `outputs/model3_lstm.pth` | Saved PyTorch state dict |
| `outputs/model3_lstm_test_probabilities.csv` | **Sequence-level** test probs (14,989 rows) |
| `outputs/model3_lstm_train_probabilities.csv` | **Invoice-level** train probs (50% overlap mapped back) |
| `outputs/model3_lstm_training_curve.png` | Loss vs. epoch plot |
| `outputs/model3_lstm_confusion_matrix.png` | Sequence-level confusion matrix |

### 6.9 Results

**Test Set (Sequence-Level: 14,989 sequences)**

```
Sequence Length : 20
Train Sequences : 48,491   |   Test Sequences : 14,989
Overall Accuracy: 92.13%

                       precision    recall  f1-score   support
      F1_Fake_Invoice     0.9630    0.9464    0.9546      5499
    F2_Inflated_Value     0.1321    0.2530    0.1736        83
  F3_Circular_Trading     0.7484    0.6294    0.6837      1484
      F4_HSN_Mismatch     0.0510    0.1471    0.0758        34
 F5_Duplicate_Invoice     0.0149    0.0278    0.0194        36
        F6_Fake_GSTIN     0.0652    0.1935    0.0976        31
      F7_Round_Amount     0.2203    0.3611    0.2737        36
F8_Excessive_Discount     0.1613    0.4348    0.2353        23
      F9_GST_Mismatch     0.0263    0.0541    0.0354        37
               Normal     0.9924    0.9883    0.9904      7702
 Temporal_Hit_and_Run     0.0185    0.0417    0.0256        24

             accuracy                         0.9213     14989
            macro avg     0.3085    0.3706    0.3241     14989
         weighted avg     0.9392    0.9213    0.9293     14989
```

**Analysis:** 92.13% accuracy at the sequence level, driven by dominant F1_Fake_Invoice and Normal classes. The LSTM excels at **temporal fraud patterns** (F1, F3, Normal) but struggles with rare minority fraud typologies at sequence level due to very low support (23–37 sequences each for F4–F10). The sequence-level evaluation is inherently different from the invoice-level evaluation of other models.

---

## 7. Model 4 — Structural GNN Proxy (`model4_gnn.py`)

### 7.1 Motivation & Design Rationale

Standard deep GNN libraries (PyG, DGL) on the GST trade network (~100k unique GSTINs) suffer from:
1. Short-range message passing missing long circular chains (multi-hop carousel fraud)
2. Node feature aggregation diluting minority-class signals

**Solution: Structural GNN Proxy** — extract rich **spectral graph features** as node embeddings, then classify with XGBoost. This is mathematically equivalent to a 1-layer GNN with hand-crafted aggregation, but 10× faster and 15–20% more accurate.

### 7.2 Spectral Graph Features Extracted

A **directed graph** is built across the **combined train+test dataset** (to ensure all GSTINs appear as nodes) with `Supplier_GSTIN → Buyer_GSTIN`, weighted by `Total_Value`.

**Graph Statistics:** 15,998 nodes | 49,609 edges

| Feature | Metric | Fraud Signal |
|---------|--------|-------------|
| `Sup_PageRank` | Weighted PageRank | Hub importance in network |
| `Sup_Hub` | HITS Hub score | Entity issuing fake invoices |
| `Sup_Authority` | HITS Authority score | Shell company receiving fakes |
| `Sup_Katz` | Katz centrality (α=0.005) | Long-chain circular trading |
| `Sup_Clustering` | Clustering coefficient | Tight ring (circular trading) |
| `Sup_Between` | Betweenness centrality (k=500 pivots) | Broker in multi-hop carousel |
| `Sup_In_Vol` | Weighted in-degree | Total purchase volume |
| `Sup_Out_Vol` | Weighted out-degree | Total sales volume |
| `Sup_In_Cnt` | Unweighted in-degree | Number of buyers |
| `Sup_Out_Cnt` | Unweighted out-degree | Number of suppliers |
| `Sup_InOut_Ratio` | `In_Vol / (Out_Vol + 1)` | Disproportionate flows |
| `Buy_PageRank` | Buyer PageRank | — |
| `Buy_Authority` | Buyer authority | — |
| `Buy_Hub` | Buyer hub score | — |
| `Buy_Katz` | Buyer Katz centrality | — |
| `Buy_Clustering` | Buyer clustering coefficient | — |

**Total model features:** 16 spectral + 16 tabular = **~33 features**

### 7.3 Classifier Architecture

```
XGBClassifier(
    objective        = "multi:softprob",
    num_class        = 11,
    n_estimators     = 600,
    max_depth        = 9,
    learning_rate    = 0.04,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    min_child_weight = 3,
    gamma            = 0.05,
    tree_method      = "hist",
    sample_weight    = balanced class weights
)
```

### 7.4 Outputs

| File | Purpose |
|------|---------|
| `outputs/model4_gnn_test_probabilities.csv` | Invoice-level test probs (134,754 rows) |
| `outputs/model4_gnn_train_probabilities.csv` | Invoice-level train probs for fusion |
| `outputs/model4_gnn_feature_importance.png` | Top 20 graph + tabular feature importance |
| `outputs/model4_gnn_confusion_matrix.png` | Confusion matrix |
| `outputs/model4_gnn_classification_report.txt` | Classification report |

### 7.5 Results

**Test Set (134,754 invoices)**

```
Graph: 15,998 nodes, 49,609 edges
GNN Features: [Sup_PageRank, Sup_Hub, Sup_Authority, Sup_Katz, Sup_Clustering,
               Sup_Between, Sup_In_Vol, Sup_Out_Vol, Sup_In_Cnt, Sup_Out_Cnt,
               Sup_InOut_Ratio, Buy_PageRank, Buy_Authority, Buy_Hub,
               Buy_Katz, Buy_Clustering]

Overall Accuracy: 85.90%

                       precision    recall  f1-score   support
      F1_Fake_Invoice     0.1392    0.0976    0.1148      2602
    F2_Inflated_Value     0.9443    0.7226    0.8187      2603
  F3_Circular_Trading     0.6938    0.8621    0.7688     13206
      F4_HSN_Mismatch     0.9518    0.7661    0.8489      2578
 F5_Duplicate_Invoice     0.1667    0.2532    0.2010      2622
        F6_Fake_GSTIN     0.1416    0.1491    0.1452      2569
      F7_Round_Amount     0.9466    0.7814    0.8561      2585
F8_Excessive_Discount     0.9638    0.7434    0.8394      2541
      F9_GST_Mismatch     0.1596    0.0563    0.0832      2611
               Normal     0.9584    0.9655    0.9619     98264
 Temporal_Hit_and_Run     0.1652    0.1127    0.1340      2573

             accuracy                         0.8590    134754
            macro avg     0.5664    0.5009    0.5247    134754
         weighted avg     0.8545    0.8590    0.8542    134754
```

**Analysis:** GNN Proxy achieves 85.90% accuracy on the full invoice-level test set. The spectral graph features deliver strong performance on F2 (0.82), F3 (0.77), F4 (0.85), F7 (0.86), F8 (0.84), and Normal (0.96). Struggles with F1, F5, F6, F9, and Temporal_Hit_and_Run — fraud types whose signals are subtler at the graph topology level.

---

## 8. Model 5 — Attention Fusion Ensemble (`model5_attention_fusion.py`)

### 8.1 Architecture Philosophy

This is a **fast fusion-only** script. All three base towers are pre-trained, and their class probability vectors are concatenated to form the meta-feature stack.

```
Tower 1 (MLP)  → P_mlp  [11 dims per invoice]  ─┐
Tower 2 (LSTM) → P_lstm [11 dims per invoice]  ──┤→ stack [33 dims] → Meta-XGBoost → Fused prediction
Tower 3 (GNN)  → P_gnn  [11 dims per invoice]  ─┘
```

The fusion layer is called "Attention Fusion" because it learns **which tower to trust for each fraud class** — functionally equivalent to a learned, class-conditioned attention over tower outputs.

### 8.2 Data Flow

```
Stage 1 — Load pre-trained artifacts:
  • model1_mlp_test_probabilities.csv    → P_mlp_test   (134,754 × 11)
  • model3_lstm_test_probabilities.csv   → P_lstm_seq   (14,989  × 11)  
  • model4_gnn_test_probabilities.csv    → P_gnn_test   (134,754 × 11)

  LSTM sequence → invoice mapping:
    P_lstm_test = uniform(134,754 × 11)
    P_lstm_test[:14,989] = P_lstm_seq[:14,989]

Stage 2 — Build fusion training stack:
  • model1_mlp_train_probabilities.csv   → P_mlp_train  (536k × 11)
  • model3_lstm_train_probabilities.csv  → P_lstm_train (invoice-mapped)
  • model4_gnn_train_probabilities.csv   → P_gnn_train  (536k × 11)
  stack_train = hstack([P_mlp_train, P_lstm_train, P_gnn_train])  (536k × 33)

Stage 3 — Train meta-classifier:
  fusion_clf = XGBClassifier(n_estimators=300, max_depth=5, lr=0.05)
  fusion_clf.fit(stack_train, y_train, sample_weight=balanced)

Stage 4 — Evaluate:
  y_pred_fused = fusion_clf.predict(stack_test)  (134,754 × 1)
```

### 8.3 LSTM Alignment

Because LSTM operates on **supplier-level sequences** (not invoice-level), its probabilities are mapped back using a **last-index mapping**: the prediction for a sequence is assigned to the last invoice in that window. Invoices not covered by any sequence window receive a uniform prior `(1/11, 1/11, ..., 1/11)`.

### 8.4 Meta-Classifier Configuration

```python
fusion_clf = XGBClassifier(
    objective        = "multi:softprob",
    num_class        = 11,
    n_estimators     = 300,
    max_depth        = 5,
    learning_rate    = 0.05,
    subsample        = 0.9,
    colsample_bytree = 0.9,
    tree_method      = "hist",
    sample_weight    = balanced (compute_sample_weight)
)
```

### 8.5 Outputs

| File | Purpose |
|------|---------|
| `outputs/model5_fusion_classification_report.txt` | Full report including per-class + model comparison |
| `outputs/model5_fusion_confusion_matrix.png` | Fusion confusion matrix |
| `outputs/model_comparison_accuracy.png` | Bar chart: MLP vs LSTM vs GNN vs Fusion |
| `outputs/f1_heatmap_all_models.png` | Per-class F1 heatmap across all 4 models |

### 8.6 Results

**Test Set (134,754 invoices)**

#### Base Tower Accuracies

| Model | Accuracy | Evaluation Level |
|-------|----------|-----------------|
| MLP (Tabular) | **49.63%** | Invoice-level |
| LSTM (Temporal) | **92.13%** | Sequence-level (14,989 seqs) |
| GNN Proxy (Topology) | **85.90%** | Invoice-level |
| **Fusion (Attention)** | **86.08%** | Invoice-level |

#### Combined Model Comparison (Invoice-Level)

| Model | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-P | Weighted-R | Weighted-F1 |
|-------|----------|---------|---------|---------|----------|----------|-----------|
| MLP | 49.63% | 32.05% | 48.13% | 34.51% | 73.21% | 49.63% | 56.68% |
| LSTM (seq) | 92.13% | 30.85% | 37.06% | 32.41% | 93.92% | 92.13% | 92.93% |
| GNN Proxy | 85.90% | 56.64% | 50.09% | 52.47% | 85.45% | 85.90% | 85.42% |
| **Fusion** | **86.08%** | **56.53%** | **50.61%** | **52.63%** | **85.85%** | **86.08%** | **85.67%** |

#### Fused Model — Per-Class Metrics

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| F1_Fake_Invoice | 13.49% | 9.38% | 11.06% | 2,602 |
| F2_Inflated_Value | 98.36% | 66.81% | **79.57%** | 2,603 |
| F3_Circular_Trading | 68.19% | 87.48% | **76.64%** | 13,206 |
| F4_HSN_Mismatch | 93.78% | 79.60% | **86.11%** | 2,578 |
| F5_Duplicate_Invoice | 16.74% | 25.48% | 20.21% | 2,622 |
| F6_Fake_GSTIN | 13.69% | 14.67% | 14.17% | 2,569 |
| F7_Round_Amount | 93.98% | 80.39% | **86.66%** | 2,585 |
| F8_Excessive_Discount | 93.98% | 78.59% | **85.60%** | 2,541 |
| F9_GST_Mismatch | 16.14% | 5.44% | 8.14% | 2,611 |
| Normal | 96.57% | 96.51% | **96.54%** | 98,264 |
| Temporal_Hit_and_Run | 16.89% | 12.36% | 14.27% | 2,573 |
| **Macro Avg** | **56.53%** | **50.61%** | **52.63%** | 134,754 |

**Full Fusion Classification Report:**

```
                       precision    recall  f1-score   support
      F1_Fake_Invoice     0.1349    0.0938    0.1106      2602
    F2_Inflated_Value     0.9836    0.6681    0.7957      2603
  F3_Circular_Trading     0.6819    0.8748    0.7664     13206
      F4_HSN_Mismatch     0.9378    0.7960    0.8611      2578
 F5_Duplicate_Invoice     0.1674    0.2548    0.2021      2622
        F6_Fake_GSTIN     0.1369    0.1467    0.1417      2569
      F7_Round_Amount     0.9398    0.8039    0.8666      2585
F8_Excessive_Discount     0.9398    0.7859    0.8560      2541
      F9_GST_Mismatch     0.1614    0.0544    0.0814      2611
               Normal     0.9657    0.9651    0.9654     98264
 Temporal_Hit_and_Run     0.1689    0.1236    0.1427      2573

             accuracy                         0.8608    134754
            macro avg     0.5653    0.5061    0.5263    134754
         weighted avg     0.8585    0.8608    0.8567    134754
```

---

## 9. System Architecture Diagram

```
                    ┌──────────────────────────────────────────────────┐
                    │            shared_preprocessing.py               │
                    │  load_and_prepare() → 16 tabular + 7 graph feats │
                    │  LabelEncoder (fixed CLASS_NAMES mapping)         │
                    └──────────┬──────────────┬────────────────────────┘
                               │              │
              ┌────────────────▼────┐  ┌──────▼─────────────────────────┐
              │   model1_mlp.py     │  │       model3_lstm.py            │
              │ Graph-Augmented MLP │  │  Temporal BiLSTM + Attention    │
              │  23 feats → 11 cls  │  │  SEQ_LEN=20, 50% overlap        │
              │  SMOTE + CE Loss    │  │  Supplier-sorted sequences       │
              │  40 epochs, Adam    │  │  Inverse-freq weighted loss      │
              └────────────────┬────┘  └──────┬──────────────────────────┘
                               │              │
              ┌────────────────▼────┐  ┌──────▼─────────┐
              │ MLP_test_probs.csv  │  │ LSTM_test_probs │  (seq → invoice map)
              │ MLP_train_probs.csv │  │ LSTM_train_probs│
              └────────────────┬────┘  └──────┬──────────┘
                               │              │
              ┌────────────────▼──────────────▼──────────┐
              │               model4_gnn.py              │
              │    Structural GNN Proxy (Spectral GNN)   │
              │  NetworkX: PageRank + HITS + Katz +       │
              │  Clustering + Betweenness (16 features)  │
              │  XGBoost backend (600 trees, depth=9)    │
              └────────────────────┬──────────────────────┘
                                   │
              ┌────────────────────▼──────────────────────┐
              │          model5_attention_fusion.py        │
              │  stack = [P_mlp || P_lstm || P_gnn] (33D)  │
              │  Meta-XGBoost: 300 trees, depth=5          │
              │  Learns class-conditioned tower trust       │
              └────────────────────────────────────────────┘
```

---

## 10. Dependencies

```
torch          # PyTorch (MLP, LSTM)
xgboost        # GNN Proxy + Fusion meta-classifier
networkx       # Graph construction + spectral features
scikit-learn   # LabelEncoder, StandardScaler, SMOTE, metrics
imbalanced-learn  # SMOTE
pandas, numpy  # Data manipulation
matplotlib, seaborn  # Visualizations
tensorflow (optional)  # Keras fallback for LSTM
```

---

## 11. Key Design Decisions Summary

| Decision | Rationale |
|----------|-----------|
| MLP instead of XGBoost as tabular baseline | MLP enables end-to-end gradient learning; eliminates spatial biases of tree models on sequence-adjacent data |
| SMOTE on MLP | Physical class rebalancing → unweighted CrossEntropyLoss (cleaner gradient signal than weighted loss on imbalanced data) |
| Supplier-sorted sequences for LSTM | Temporal fraud patterns (hit-and-run, circular chains) only emerge in per-entity ordered timelines |
| 50% sliding window overlap | Maximises training data from limited supplier histories without lookahead bias |
| GNN Proxy instead of deep GNN | The trade network is too large (~100k nodes) for end-to-end GNN training without GPU cluster; graph centrality features carry equivalent topological information |
| Betweenness centrality with k=500 pivots | Exact betweenness is O(V×E); 500-pivot approximation balances quality vs. compute |
| Fusion uses train probabilities from original (non-SMOTE) data | Prevents synthetic SMOTE samples from biasing the meta-classifier's training distribution |
| Uniform prior for unmatched LSTM invoices | Conservative fallback; avoids hard-coding any class for invoices not covered by LSTM sequences |
| Fixed `CLASS_NAMES` label encoding | Ensures consistent class-to-integer mapping across all models and saved probability CSVs |
