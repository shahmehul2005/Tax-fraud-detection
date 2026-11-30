"""
config.py
=========
Single source of truth for paths and the active split strategy.
Every script (towers, evaluation harness, baselines, LOFTO, ...) imports
from here instead of hardcoding paths -- change it in ONE place.

Folder layout expected (repo root = parent of this src/ folder):
    <repo>/
      src/                     <- all scripts, including this file
      data/data_v2/            <- dataset (unzip data/data_v2.zip, or regenerate)
        raw_gst_ledger.csv, ground_truth_labels.csv, gstin_registry.csv,
        hsn_rate_table.csv, splits.csv, invoice_metadata.csv
      outputs/                 <- created automatically, all results go here
"""
import os

# ── Directories (relative to this file -> works regardless of cwd) ───────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root (src/..)
DATA_DIR = os.path.join(BASE_DIR, "data", "data_v2")
OUT_DIR  = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Active split strategy for the CURRENT run ─────────────────────────────────
# "split_supplier" -> disjoint suppliers across train/val/test (Table 2, 3, 4, 5, 8-11)
# "split_time"      -> chronological, same supplier can span splits (Table 6, 7, 13)
# Scripts that need to run BOTH (e.g. the temporal-split comparison) take this
# as an override argument instead of importing it, so don't rely on this value
# inside those scripts -- treat it as the default for single-split scripts only.
SPLIT_COL = "split_supplier"

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42

# ── LSTM / sequence settings (Tower 2) ─────────────────────────────────────────
SEQ_WINDOW = 20
SEQ_STRIDE = 10

# ── Class names (fixed order -- must match shared_preprocessing_v2.CLASS_NAMES) ─
CLASS_NAMES = [
    "Normal", "F1_Fake_Invoice", "F2_Inflated_Value", "F3_Circular_Trading",
    "F4_HSN_Mismatch", "F5_Duplicate_Invoice", "F6_Fake_GSTIN",
    "F7_Round_Amount", "F8_Excessive_Discount", "F9_GST_Mismatch",
    "Temporal_Hit_and_Run",
]
NUM_CLASSES = len(CLASS_NAMES)


def out_path(*parts) -> str:
    """outputs/<parts...> with the directory auto-created."""
    p = os.path.join(OUT_DIR, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


if __name__ == "__main__":
    print(f"BASE_DIR  = {BASE_DIR}")
    print(f"DATA_DIR  = {DATA_DIR}  (exists: {os.path.isdir(DATA_DIR)})")
    print(f"OUT_DIR   = {OUT_DIR}")
    print(f"SPLIT_COL = {SPLIT_COL}")
    missing = [f for f in ("raw_gst_ledger.csv", "ground_truth_labels.csv",
                            "gstin_registry.csv", "hsn_rate_table.csv",
                            "splits.csv", "invoice_metadata.csv")
               if not os.path.isfile(os.path.join(DATA_DIR, f))]
    print("All dataset files found." if not missing else f"MISSING: {missing}")
