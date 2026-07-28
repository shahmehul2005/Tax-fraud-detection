import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder

# Add current dir to path to import shared_preprocessing
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared_preprocessing import CLASS_NAMES

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")

# Need to properly sort and use the classes exactly as the LabelEncoder does
le = LabelEncoder()
le.fit(CLASS_NAMES)
CLASSES = le.classes_

def plot_from_csv(csv_filename, prefix, title, out_filename, cmap="Blues"):
    csv_path = os.path.join(OUT_DIR, csv_filename)
    if not os.path.exists(csv_path):
        print(f"[!] File not found: {csv_path}")
        print("    You must train this model at least once to save its probabilities.")
        return
    
    print(f"Reading {csv_filename} ...")
    df = pd.read_csv(csv_path)
    
    # Extract prob columns exactly in the correct order
    prob_cols = [f"{prefix}{c}" for c in CLASSES]
    
    # Fallback to existing logic if columns were saved differently
    if not all(col in df.columns for col in prob_cols):
        prob_cols = [col for col in df.columns if col.startswith(prefix)]
    
    # Get predictions based on argmax
    P_test = df[prob_cols].values
    y_pred = np.argmax(P_test, axis=1)
    
    # Get true labels
    y_true = df["true_label"].values
    
    fig, ax = plt.subplots(figsize=(14, 12))
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot(ax=ax, colorbar=True, xticks_rotation=45, cmap=cmap, values_format=".1%")
    
    # Bold, big font for presentation readability
    for text in disp.text_.ravel():
        text.set_fontsize(12)
        text.set_weight('bold')
        
    ax.set_title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    out_path = os.path.join(OUT_DIR, out_filename)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  --> Saved updated plot to {out_filename}\n")

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    
    print("\n" + "="*60)
    print("  FAST PLOTTING FROM SAVED PROBABILITIES")
    print("  Bypassing model retraining to safely reconstruct plots.")
    print("="*60 + "\n")

    plot_from_csv(
        "model1_mlp_test_probabilities.csv", 
        "MLP_", 
        "Model 1 — MLP Confusion Matrix\n(Multiclass GST Fraud)", 
        "model1_mlp_confusion_matrix.png",
        cmap="Blues"
    )
    
    plot_from_csv(
        "model3_lstm_test_probabilities.csv", 
        "LSTM_", 
        "Model 3 — LSTM Confusion Matrix\n(Multiclass GST Fraud)", 
        "model3_lstm_confusion_matrix.png",
        cmap="Oranges"
    )
    
    plot_from_csv(
        "model4_gnn_test_probabilities.csv", 
        "GNN_", 
        "Model 4 — GNN Proxy Confusion Matrix\n(Multiclass GST Fraud)", 
        "model4_gnn_confusion_matrix.png",
        cmap="Purples"
    )
    
    print("Done! Updated confusion matrices without running intensive training scripts.")
    print("Note: The Fusion model (model5_attention_fusion.py) trains in seconds, so you can just re-run that script directly to update its plot.\n")
