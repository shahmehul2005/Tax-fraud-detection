# GST Fraud Detection — Multiclass Classification System

This repository implements an advanced **11-class fraud typology detection system** for Goods and Services Tax (GST) invoice ledger data. It leverages a three-tower ensemble architecture, where each tower captures a distinct data modality (tabular features, temporal sequences, and graph topology). The outputs are fused by a learned Attention-based meta-classifier.

## 🚀 Key Highlights
- **Multi-Modal Architecture**: Integrates Deep Learning (MLP), Sequence Modeling (Bidirectional LSTM with Attention), and Graph Learning (Structural Spectral Features).
- **Heterogeneous Graph Processing**: Extracts structural graph signals (PageRank, Katz Centrality, HITS) from a massive trade network to detect complex multi-hop carousel fraud.
- **Handling Extreme Class Imbalance**: Incorporates SMOTE and inverse-frequency class weights for a robust signal across minority fraud classes.
- **Attention Fusion**: Uses a meta-XGBoost layer to intelligently learn which tower to trust for each specific fraud class.

## 📊 Dataset & Fraud Typologies
The system targets 10 distinct fraud types and a `Normal` class. The test set comprises over 134,000 invoices with extreme class imbalance.

| Class Label | Description |
|------------|-------------|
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

## 🏗️ Architecture Design

1. **Tower 1 (MLP)**: Graph-Augmented Tabular PyTorch MLP trained with SMOTE. Extracts dense representations from numerical and categorical invoice data.
2. **Tower 2 (Temporal LSTM)**: Bidirectional LSTM + Self-Attention. Processes time-sorted invoice sequences per supplier to catch temporal patterns like `Temporal_Hit_and_Run` and repeating circular loops.
3. **Tower 3 (Structural GNN Proxy)**: Handcrafted spectral graph embeddings (PageRank, HITS, Katz, Betweenness) fed into XGBoost, effectively acting as a 1-layer graph neural network capable of handling 100k+ nodes efficiently.
4. **Attention Fusion**: A Meta-XGBoost classifier that concatenates the output probabilities of the three towers and learns class-conditioned tower trust.

## 📈 Results

The Attention Fusion model achieves **86.08% overall accuracy** on the extremely imbalanced dataset, significantly outperforming individual towers on challenging multi-hop fraud classes.

- **MLP**: 49.63%
- **LSTM (Seq-Level)**: 92.13%
- **GNN Proxy**: 85.90%
- **Fusion Meta-Classifier**: **86.08%** (Invoice-Level) with vastly improved F1-scores across minority fraud classes (e.g., Circular Trading 76.64%, Excessive Discount 85.60%).

## 🛠️ Installation & Usage

1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the models in sequence (models 1, 3, and 4 must be trained before fusion):
   ```bash
   python src/model1_mlp.py
   python src/model3_lstm.py
   python src/model4_gnn.py
   python src/model5_attention_fusion.py
   ```

## 📁 Repository Structure
```
├── src/                          # Model code and preprocessing scripts
│   ├── shared_preprocessing.py
│   ├── model1_mlp.py
│   ├── model3_lstm.py
│   ├── model4_gnn.py
│   └── model5_attention_fusion.py
├── data/                         # Directory for the ledger and label CSV files
├── outputs/                      # Saved models (.pth), metrics, and plots
├── requirements.txt
└── README.md
```
