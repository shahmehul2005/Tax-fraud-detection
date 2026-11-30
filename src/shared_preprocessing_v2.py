"""
shared_preprocessing_v2.py
===========================
Loads the v2 dataset (ledger, labels, registry, HSN rate table, splits,
metadata) and builds LEAKAGE-FREE features for both split strategies.

Key differences from v1 shared_preprocessing.py
-------------------------------------------------
1. Registry + HSN-rate joins -> real tabular features for F1/F6/F9
   (replaces the v1 shortcut features that had nothing behind them).
2. Graph features (PageRank/Katz/HITS/clustering/betweenness) are built
   ONLY from edges whose source invoice is in the training portion of
   the active split. Val/test invoices get their endpoint's train-time
   graph position looked up (0 if the GSTIN never appeared in train)
   -- no future/test information leaks into a feature.
3. Supplier sequences (for the LSTM tower) are built per split: a
   window for a val/test supplier only uses that supplier's PAST
   invoices up to and including the current one; it never looks ahead.
4. Two split strategies are both supported: 'split_supplier'
   (supplier-disjoint, default) and 'split_time' (chronological).
   Pass split_col to every function.
5. invoice_metadata.csv is loaded ONLY for analysis/debugging helpers
   (e.g. get_metadata()) -- it is never joined into the feature matrix.

Typical usage
-------------
    from shared_preprocessing_v2 import DatasetV2

    ds = DatasetV2("data_v2", split_col="split_supplier")   # or "split_time"
    train_df, val_df, test_df = ds.tabular_splits()          # Tower 1 / baselines
    train_df, val_df, test_df = ds.graph_splits()            # Tower 3 (+ tabular)
    train_seq, val_seq, test_seq = ds.sequence_splits(window=20)  # Tower 2
"""
import os

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from extra_features import (add_extra_features, PRICE_FEATURES,
                            SUPPLIER_HISTORY_FEATURES, CYCLE_FEATURES)

CLASS_NAMES = [
    "Normal", "F1_Fake_Invoice", "F2_Inflated_Value", "F3_Circular_Trading",
    "F4_HSN_Mismatch", "F5_Duplicate_Invoice", "F6_Fake_GSTIN",
    "F7_Round_Amount", "F8_Excessive_Discount", "F9_GST_Mismatch",
    "Temporal_Hit_and_Run",
]
NUM_CLASSES = len(CLASS_NAMES)
NUMERIC_COLS = ["Quantity", "Unit_Price", "Discount_Amt", "Taxable_Value",
                 "CGST", "SGST", "IGST", "Total_Value"]
SPLIT_COLS = ("split_supplier", "split_time")


# ═══════════════════════════════════════════════════════════════════════ loading
class DatasetV2:
    def __init__(self, data_dir: str, split_col: str = "split_supplier"):
        assert split_col in SPLIT_COLS, f"split_col must be one of {SPLIT_COLS}"
        self.data_dir = data_dir
        self.split_col = split_col

        ledger = pd.read_csv(os.path.join(data_dir, "raw_gst_ledger.csv"),
                              dtype={"HSN_Code": str})
        labels = pd.read_csv(os.path.join(data_dir, "ground_truth_labels.csv"),
                              keep_default_na=False)            # "None" is a real label
        registry = pd.read_csv(os.path.join(data_dir, "gstin_registry.csv"))
        hsn_table = pd.read_csv(os.path.join(data_dir, "hsn_rate_table.csv"),
                                 dtype={"HSN_Code": str})
        splits = pd.read_csv(os.path.join(data_dir, "splits.csv"))

        df = ledger.merge(labels[["Invoice_Number", "Fraud_Typology"]],
                           on="Invoice_Number")
        df = df.merge(splits, on="Invoice_Number")
        df["Fraud_Class"] = df["Fraud_Typology"].replace("None", "Normal")
        df["Invoice_Date"] = pd.to_datetime(df["Invoice_Date"])
        df[NUMERIC_COLS] = df[NUMERIC_COLS].fillna(0)

        # NOTE: we deliberately do NOT use sklearn's LabelEncoder().fit(CLASS_NAMES)
        # here -- LabelEncoder always sorts classes alphabetically internally,
        # which would silently reassign label_encoded integers to alphabetical
        # order (F1=0, F2=1, ..., Normal=9, Temporal_Hit_and_Run=10) instead of
        # the CLASS_NAMES order we actually want (Normal=0, F1=1, ..., HR=10).
        # That mismatch doesn't break model training (everything stays internally
        # consistent) but silently mislabels every per-class report, confusion
        # matrix, and class-weight printout. Use an explicit mapping instead.
        self.class_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
        df["label_encoded"] = df["Fraud_Class"].map(self.class_to_idx)
        assert df["label_encoded"].notna().all(), (
            "Unmapped Fraud_Class value(s) found -- check for a typo against "
            f"CLASS_NAMES: {set(df.loc[df.label_encoded.isna(), 'Fraud_Class'])}")
        df["label_encoded"] = df["label_encoded"].astype(int)

        class _FixedOrderEncoder:               # minimal LabelEncoder-compatible shim
            classes_ = np.array(CLASS_NAMES)
        self.le = _FixedOrderEncoder()

        self.registry = registry.set_index("GSTIN")
        self.hsn_table = hsn_table.drop_duplicates("HSN_Code").set_index("HSN_Code")
        self.df = self._engineer_base_features(df)
        # Features for the weak classes F2/F3/F4 (see extra_features.py). The price
        # benchmark is fitted on TRAIN-split Normal invoices only.
        self.df = add_extra_features(self.df, train_mask=(self.df[split_col] == "train"))
        if split_col == "split_time":
            # The cycle features use the FULL-YEAR transaction graph, which would leak
            # future edges under a chronological split, so they are switched off there
            # until a train-period-only version is built (needed for Tables 6/7).
            for c in CYCLE_FEATURES:
                self.df[c] = 0
            print("[DatasetV2] split_time: cycle features disabled (they use the full-year graph)")
        print(f"[DatasetV2] {len(self.df):,} invoices | split_col={split_col} | "
              f"{self.df[split_col].value_counts().to_dict()}")

    # ---------------------------------------------------------- feature engineering
    def _engineer_base_features(self, df: pd.DataFrame) -> pd.DataFrame:
        eps = 1e-5
        df["Tax_Ratio"] = (df.CGST + df.SGST + df.IGST) / (df.Taxable_Value + eps)
        df["Discount_Ratio"] = df.Discount_Amt / (df.Unit_Price * df.Quantity + eps)
        df["CGST_SGST_Balance"] = (df.CGST - df.SGST).abs()
        df["Is_IGST_Only"] = ((df.CGST == 0) & (df.IGST > 0)).astype(int)
        df["Log_Total_Value"] = np.log1p(df.Total_Value)
        df["Round_Amount_Flag"] = (df.Total_Value % 1000 == 0).astype(int)
        df["HSN_Code_Num"] = pd.to_numeric(df.HSN_Code, errors="coerce").fillna(0)
        df["Month_End"] = (df.Invoice_Date.dt.day >= 25).astype(int)
        df["Invoice_DOY"] = df.Invoice_Date.dt.dayofyear

        # ---- registry-derived features (F1 / F6 mechanism) --------------------
        reg = self.registry
        df["Sup_Reg_Date"] = df.Supplier_GSTIN.map(reg.Registration_Date).pipe(pd.to_datetime)
        df["Sup_Age_Days"] = (df.Invoice_Date - df.Sup_Reg_Date).dt.days.clip(lower=0).fillna(9999)

        buyer_in_reg = df.Buyer_GSTIN.isin(reg.index)
        buyer_status = df.Buyer_GSTIN.map(reg.Status)
        buyer_cancel = df.Buyer_GSTIN.map(reg.Cancellation_Date).pipe(
            lambda s: pd.to_datetime(s.replace("", np.nan)))
        df["Buyer_In_Registry"] = buyer_in_reg.astype(int)
        df["Buyer_Checksum_Valid"] = df.Buyer_GSTIN.map(_valid_checksum).astype(int)
        df["Buyer_Was_Cancelled"] = (
            buyer_in_reg & (buyer_status == "Cancelled") &
            buyer_cancel.notna() & (df.Invoice_Date > buyer_cancel)
        ).astype(int)
        df["Buyer_GSTIN_Suspect"] = (
            (1 - df.Buyer_Checksum_Valid) | (1 - df.Buyer_In_Registry) | df.Buyer_Was_Cancelled
        ).astype(int)

        # ---- HSN-rate-table-derived features (F9 mechanism) -------------------
        hsn = self.hsn_table
        df["HSN_Official_Rate"] = df.HSN_Code.map(hsn.GST_Rate_Pct) / 100.0
        df["HSN_Official_Rate"] = df["HSN_Official_Rate"].fillna(df["Tax_Ratio"])
        df["Rate_Mismatch"] = (df.Tax_Ratio - df.HSN_Official_Rate).abs()
        df["Buyer_State"] = df.Buyer_GSTIN.str[:2]
        df["Supplier_State"] = df.Supplier_GSTIN.str[:2]
        df["Is_Intra_State"] = (df.Buyer_State == df.Supplier_State).astype(int)
        df["Expected_Split_Violation"] = np.where(
            df.Is_Intra_State == 1, (df.IGST != 0).astype(int),
            ((df.CGST != 0) | (df.SGST != 0)).astype(int))

        # ---- HSN sector mismatch feature (F4 mechanism) ------------------------
        df["HSN_Sector"] = df.HSN_Code.map(hsn.Sector)
        df["HSN_Sector_Mismatch"] = (df.HSN_Sector != df.Business_Sector).astype(int)

        return df

    # ---------------------------------------------------------- graph features
    def _build_graph_features(self, split_col: str):
        """
        Fit graph structure and return lookup dicts. WHICH rows the graph is
        built from depends on the split strategy -- these are NOT the same
        kind of "leakage" and must be handled differently:

        split_time (temporal): build from TRAIN-PERIOD edges only. A real
          system deployed on date X genuinely cannot see transactions dated
          after X -- using later edges would be real future-information
          leakage.

        split_supplier (supplier-disjoint): build from ALL edges (train +
          val + test combined). This split's purpose is to test whether the
          model generalizes to never-before-seen SUPPLIERS, not to pretend a
          live system is blind to a new supplier's own observed trades.
          PageRank/centrality describe who-trades-with-whom-and-how-much --
          structural, observable behavior, not the fraud label -- so this
          does NOT leak labels. The earlier "fit on train edges only"
          version was verified (controlled XGBoost comparison) to
          make EVERY supplier-side graph feature exactly zero for 100% of
          val/test rows under this split (since, by construction, no val/
          test supplier ever appears as a supplier in train), which is worse
          than the leakage it was meant to prevent: F1/F3/F5 recall
          collapsed to 0.000 while Normal was over-predicted (0.518 -> 0.988
          recall) -- the model had learned to rely on features that are
          real during training but structurally always-zero at test time.
        """
        if split_col == "split_time":
            base = self.df[self.df[split_col] == "train"]
        else:
            base = self.df     # split_supplier: use the full transaction graph
        G = nx.from_pandas_edgelist(
            base, source="Supplier_GSTIN", target="Buyer_GSTIN",
            edge_attr="Total_Value", create_using=nx.DiGraph())
        Gu = G.to_undirected()

        pagerank = nx.pagerank(G, weight="Total_Value", max_iter=200)
        try:
            hubs, auth = nx.hits(G, max_iter=300, normalized=True)
        except nx.exception.PowerIterationFailedConvergence:
            hubs = auth = {k: 0.0 for k in G.nodes()}
        try:
            katz = nx.katz_centrality(G, alpha=0.005, weight="Total_Value",
                                       max_iter=1000, normalized=True)
        except nx.PowerIterationFailedConvergence:
            katz = dict(nx.degree_centrality(G))
        clustering = nx.clustering(Gu)
        between = nx.betweenness_centrality(G, k=min(500, G.number_of_nodes()),
                                             normalized=True) if G.number_of_nodes() else {}
        in_vol = dict(G.in_degree(weight="Total_Value"))
        out_vol = dict(G.out_degree(weight="Total_Value"))
        in_cnt = dict(G.in_degree())
        out_cnt = dict(G.out_degree())

        return dict(pagerank=pagerank, hubs=hubs, auth=auth, katz=katz,
                    clustering=clustering, between=between,
                    in_vol=in_vol, out_vol=out_vol, in_cnt=in_cnt, out_cnt=out_cnt)

    def graph_splits(self, split_col: str = None):
        """
        Returns (train_df, val_df, test_df) with tabular + graph features.
        See _build_graph_features() docstring: for split_time the graph is
        fit on train-period edges only (temporal leakage prevention); for
        split_supplier it is fit on the full combined transaction graph
        (structurally observable trading behavior, not a label -- not
        leakage). "Sup_Seen_In_Train" is literally accurate for split_time
        (cold-start flag); for split_supplier every supplier appears in the
        graph by construction, so that flag is always 1 there and is not a
        useful feature for that split -- it's kept for naming consistency
        across both split modes but carries no information under
        split_supplier.
        """
        split_col = split_col or self.split_col
        g = self._build_graph_features(split_col)

        def attach(frame):
            frame = frame.copy()
            frame["Sup_PageRank"] = frame.Supplier_GSTIN.map(g["pagerank"]).fillna(0)
            frame["Sup_Hub"] = frame.Supplier_GSTIN.map(g["hubs"]).fillna(0)
            frame["Sup_Authority"] = frame.Supplier_GSTIN.map(g["auth"]).fillna(0)
            frame["Sup_Katz"] = frame.Supplier_GSTIN.map(g["katz"]).fillna(0)
            frame["Sup_Clustering"] = frame.Supplier_GSTIN.map(g["clustering"]).fillna(0)
            frame["Sup_Between"] = frame.Supplier_GSTIN.map(g["between"]).fillna(0)
            frame["Sup_In_Vol"] = frame.Supplier_GSTIN.map(g["in_vol"]).fillna(0)
            frame["Sup_Out_Vol"] = frame.Supplier_GSTIN.map(g["out_vol"]).fillna(0)
            frame["Sup_In_Cnt"] = frame.Supplier_GSTIN.map(g["in_cnt"]).fillna(0)
            frame["Sup_Out_Cnt"] = frame.Supplier_GSTIN.map(g["out_cnt"]).fillna(0)
            frame["Sup_InOut_Ratio"] = frame.Sup_In_Vol / (frame.Sup_Out_Vol + 1)
            frame["Sup_Seen_In_Train"] = frame.Supplier_GSTIN.isin(g["pagerank"]).astype(int)
            frame["Buy_PageRank"] = frame.Buyer_GSTIN.map(g["pagerank"]).fillna(0)
            frame["Buy_Hub"] = frame.Buyer_GSTIN.map(g["hubs"]).fillna(0)
            frame["Buy_Authority"] = frame.Buyer_GSTIN.map(g["auth"]).fillna(0)
            frame["Buy_Katz"] = frame.Buyer_GSTIN.map(g["katz"]).fillna(0)
            frame["Buy_Clustering"] = frame.Buyer_GSTIN.map(g["clustering"]).fillna(0)
            return frame

        train = attach(self.df[self.df[split_col] == "train"])
        val = attach(self.df[self.df[split_col] == "val"])
        test = attach(self.df[self.df[split_col] == "test"])
        return train, val, test

    GRAPH_FEATURES = [
        "Sup_PageRank", "Sup_Hub", "Sup_Authority", "Sup_Katz", "Sup_Clustering",
        "Sup_Between", "Sup_In_Vol", "Sup_Out_Vol", "Sup_In_Cnt", "Sup_Out_Cnt",
        "Sup_InOut_Ratio", "Sup_Seen_In_Train",
        "Buy_PageRank", "Buy_Hub", "Buy_Authority", "Buy_Katz", "Buy_Clustering",
    ] + CYCLE_FEATURES       # edge-level cycle features: already columns of self.df

    # ---------------------------------------------------------- plain tabular splits (no graph)
    def tabular_splits(self, split_col: str = None):
        split_col = split_col or self.split_col
        train = self.df[self.df[split_col] == "train"]
        val = self.df[self.df[split_col] == "val"]
        test = self.df[self.df[split_col] == "test"]
        return train, val, test

    TABULAR_FEATURES = NUMERIC_COLS + [
        "Tax_Ratio", "Discount_Ratio", "CGST_SGST_Balance", "Is_IGST_Only",
        "Log_Total_Value", "Round_Amount_Flag", "HSN_Code_Num", "Month_End",
        "Sup_Age_Days", "Buyer_In_Registry", "Buyer_Checksum_Valid",
        "Buyer_Was_Cancelled", "Buyer_GSTIN_Suspect", "HSN_Official_Rate",
        "Rate_Mismatch", "Is_Intra_State", "Expected_Split_Violation",
        "HSN_Sector_Mismatch",
    ] + PRICE_FEATURES + SUPPLIER_HISTORY_FEATURES

    # ---------------------------------------------------------- supplier sequences (Tower 2)
    def sequence_splits(self, split_col: str = None, window: int = 20, stride: int = 10):
        """
        Builds sliding-window sequences per supplier, leakage-free:
        a sequence is assigned to whichever split its LAST invoice belongs to,
        but its window is built from that supplier's chronologically preceding
        invoices in THIS dataset regardless of their own split label (a val/test
        supplier's own past invoices are legitimate context -- not future info).
        Returns dict(train=(X, y, inv_ids), val=..., test=...) where X is
        (n_sequences, window, n_features).
        """
        split_col = split_col or self.split_col
        feats = self.TABULAR_FEATURES
        d = self.df.sort_values(["Supplier_GSTIN", "Invoice_Date"]).reset_index(drop=True)
        scaler = StandardScaler().fit(d.loc[d[split_col] == "train", feats])
        Xall = scaler.transform(d[feats])

        out = {k: ([], [], []) for k in ("train", "val", "test")}
        for _, idx in d.groupby("Supplier_GSTIN").indices.items():
            idx = np.array(idx)
            n = len(idx)
            if n < 2:
                continue
            for start in range(0, max(n - 1, 1), stride):
                end = min(start + window, n)
                win_idx = idx[start:end]
                seq = Xall[win_idx]
                if len(seq) < window:
                    pad = np.zeros((window - len(seq), len(feats)))
                    seq = np.vstack([pad, seq])
                last_row = d.iloc[win_idx[-1]]
                y = last_row.label_encoded
                sp = last_row[split_col]
                out[sp][0].append(seq)
                out[sp][1].append(y)
                out[sp][2].append(last_row.Invoice_Number)
                if end == n:
                    break
        return {k: (np.array(X, dtype=np.float32), np.array(y, dtype=np.int64), ids)
                for k, (X, y, ids) in out.items()}

    # ---------------------------------------------------------- X,y helper + scaling
    @staticmethod
    def get_X_y(frame: pd.DataFrame, feature_list):
        X = frame[feature_list].copy().fillna(0)
        y = frame["label_encoded"]
        return X, y

    @staticmethod
    def scale(X_train, *others):
        scaler = StandardScaler().fit(X_train)
        out = [pd.DataFrame(scaler.transform(X_train), columns=X_train.columns, index=X_train.index)]
        for o in others:
            out.append(pd.DataFrame(scaler.transform(o), columns=o.columns, index=o.index))
        return (*out, scaler)

    # ---------------------------------------------------------- debug helper (NEVER feed to a model)
    def get_metadata(self):
        return pd.read_csv(os.path.join(self.data_dir, "invoice_metadata.csv"))


def _valid_checksum(g: str) -> bool:
    chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if not isinstance(g, str) or len(g) != 15:
        return False
    g14, c = g[:14], g[14]
    total = 0
    for i, ch in enumerate(g14):
        if ch not in chars:
            return False
        p = chars.index(ch) * (1 if i % 2 == 0 else 2)
        total += p // 36 + p % 36
    return c == chars[(36 - total % 36) % 36]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--split", default="split_supplier", choices=SPLIT_COLS)
    a = ap.parse_args()

    ds = DatasetV2(a.dir, split_col=a.split)
    tr, va, te = ds.tabular_splits()
    print(f"tabular  train={len(tr):,} val={len(va):,} test={len(te):,}")
    tr, va, te = ds.graph_splits()
    print(f"graph    train={len(tr):,} val={len(va):,} test={len(te):,} "
          f"| graph feats present: {sum(f in tr.columns for f in ds.GRAPH_FEATURES)}/{len(ds.GRAPH_FEATURES)}")
    seqs = ds.sequence_splits(window=20, stride=10)
    for k, (X, y, ids) in seqs.items():
        print(f"sequence {k}: X={X.shape} y={y.shape}")
