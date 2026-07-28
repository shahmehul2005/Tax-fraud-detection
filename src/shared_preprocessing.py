"""
shared_preprocessing.py
========================
Common data loading, feature engineering, and label encoding shared
across all GST Fraud multiclass detection models.

Target: Fraud_Class (11 classes)
  Normal, F1_Fake_Invoice, F2_Inflated_Value, F3_Circular_Trading,
  F4_HSN_Mismatch, F5_Duplicate_Invoice, F6_Fake_GSTIN,
  F7_Round_Amount, F8_Excessive_Discount, F9_GST_Mismatch,
  Temporal_Hit_and_Run
"""

import pandas as pd
import numpy as np
import networkx as nx
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ── Class definitions ──────────────────────────────────────────────────────────
CLASS_NAMES = [
    "Normal",
    "F1_Fake_Invoice",
    "F2_Inflated_Value",
    "F3_Circular_Trading",
    "F4_HSN_Mismatch",
    "F5_Duplicate_Invoice",
    "F6_Fake_GSTIN",
    "F7_Round_Amount",
    "F8_Excessive_Discount",
    "F9_GST_Mismatch",
    "Temporal_Hit_and_Run",
]
NUM_CLASSES = len(CLASS_NAMES)

NUMERIC_COLS = [
    "Quantity", "Unit_Price", "Discount_Amt",
    "Taxable_Value", "CGST", "SGST", "IGST", "Total_Value",
]


# ── Main loader ────────────────────────────────────────────────────────────────
def load_and_prepare(
    ledger_path: str,
    labels_path: str,
    build_graph: bool = True,
) -> pd.DataFrame:
    """
    Load, merge, and engineer features.

    Returns a DataFrame with:
      - Original columns
      - Engineered tabular features
      - (optionally) Graph topology features
      - 'Fraud_Class'   : string label
      - 'label_encoded' : integer label (0-10, sorted alphabetically
                          so 'Normal' == 6 by sklearn default; we remap
                          Normal to 0 for readability)
    """
    print(f"  Loading ledger  : {ledger_path}")
    print(f"  Loading labels  : {labels_path}")
    ledger = pd.read_csv(ledger_path)
    labels = pd.read_csv(labels_path)
    df = pd.merge(ledger, labels, on="Invoice_Number")

    # ── Multiclass target ────────────────────────────────────────────────
    df["Fraud_Class"] = df["Fraud_Typology"].fillna("Normal")

    # ── Numeric fill ─────────────────────────────────────────────────────
    df[NUMERIC_COLS] = df[NUMERIC_COLS].fillna(0)

    # ── Tabular feature engineering ──────────────────────────────────────
    df["Tax_Ratio"]        = (df["CGST"] + df["SGST"] + df["IGST"]) / (df["Taxable_Value"] + 1e-5)
    df["Discount_Ratio"]   = df["Discount_Amt"] / (df["Unit_Price"] * df["Quantity"] + 1e-5)
    df["CGST_SGST_Balance"]= (df["CGST"] - df["SGST"]).abs()       # should be 0 for intra-state
    df["Is_IGST_Only"]     = (df["CGST"] == 0) & (df["IGST"] > 0)  # inter-state flag
    df["Is_IGST_Only"]     = df["Is_IGST_Only"].astype(int)
    df["Price_Quantile"]   = pd.qcut(df["Unit_Price"], 10, labels=False, duplicates="drop")
    df["Log_Total_Value"]  = np.log1p(df["Total_Value"])
    df["Round_Amount_Flag"]= (df["Total_Value"] % 1000 == 0).astype(int)  # suspicious round values
    df["HSN_Code"]         = df["HSN_Code"].fillna(0).astype(int)

    # ── Graph features ───────────────────────────────────────────────────
    if build_graph:
        df = _add_graph_features(df)

    # ── Label encoding ───────────────────────────────────────────────────
    le = LabelEncoder()
    le.fit(CLASS_NAMES)                      # fix class→int mapping
    df["label_encoded"] = le.transform(df["Fraud_Class"])

    print(f"  Shape after merge: {df.shape}")
    print(f"  Class distribution:\n{df['Fraud_Class'].value_counts()}\n")
    return df, le


def _add_graph_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build directed graph and extract per-node topology features."""
    print("  Building transaction graph …")
    G = nx.from_pandas_edgelist(
        df,
        source="Supplier_GSTIN",
        target="Buyer_GSTIN",
        edge_attr="Total_Value",
        create_using=nx.DiGraph(),
    )

    pagerank   = nx.pagerank(G, weight="Total_Value")
    in_degree  = dict(G.in_degree(weight="Total_Value"))
    out_degree = dict(G.out_degree(weight="Total_Value"))

    df["Supplier_PageRank"]    = df["Supplier_GSTIN"].map(pagerank).fillna(0)
    df["Supplier_In_Volume"]   = df["Supplier_GSTIN"].map(in_degree).fillna(0)
    df["Supplier_Out_Volume"]  = df["Supplier_GSTIN"].map(out_degree).fillna(0)
    df["Supplier_InOut_Ratio"] = df["Supplier_In_Volume"] / (df["Supplier_Out_Volume"] + 1)

    # Buyer-side graph features (also discriminative)
    df["Buyer_PageRank"]       = df["Buyer_GSTIN"].map(pagerank).fillna(0)
    df["Buyer_In_Volume"]      = df["Buyer_GSTIN"].map(in_degree).fillna(0)
    df["Buyer_Out_Volume"]     = df["Buyer_GSTIN"].map(out_degree).fillna(0)

    print("  Graph features attached.")
    return df


# ── Feature-set definitions ────────────────────────────────────────────────────
TABULAR_FEATURES = NUMERIC_COLS + [
    "Tax_Ratio", "Discount_Ratio", "CGST_SGST_Balance",
    "Is_IGST_Only", "Price_Quantile", "Log_Total_Value",
    "Round_Amount_Flag", "HSN_Code",
]

GRAPH_FEATURES = [
    "Supplier_PageRank", "Supplier_In_Volume", "Supplier_Out_Volume",
    "Supplier_InOut_Ratio", "Buyer_PageRank", "Buyer_In_Volume", "Buyer_Out_Volume",
]

ALL_FEATURES = TABULAR_FEATURES + GRAPH_FEATURES


def get_X_y(df: pd.DataFrame, use_graph: bool = True) -> tuple:
    """Return (X DataFrame, y Series) ready for sklearn models."""
    features = ALL_FEATURES if use_graph else TABULAR_FEATURES
    available = [f for f in features if f in df.columns]
    X = df[available].copy()
    y = df["label_encoded"]
    return X, y


def scale_features(X_train, X_test):
    scaler = StandardScaler()
    X_tr = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_te = pd.DataFrame(scaler.transform(X_test),      columns=X_test.columns)
    return X_tr, X_te, scaler
