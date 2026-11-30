"""
extra_features.py
==================
Features aimed at the three classes fusion could not lift (F2 Inflated Value
F1 0.31, F4 HSN Mismatch 0.31, F3 Circular Trading 0.41). Each one comes from
a measured finding, not a guess (see the error analysis, Table 4).

F2  Price_Ratio_P99, Price_Pctile_In_Sector
      Unit price relative to what CLEAN invoices of the same sector cost.
      Benchmarks are estimated from TRAIN-split Normal invoices only (like a
      market-price reference table built from historical clean data), so no
      val/test information is used. CEILING: only ~56% of F2 invoices (37%
      in the hard tier) are priced above the sector's normal maximum; the
      rest were inflated from a low base and still sit inside the normal range,
      so no price feature can recover them.

F4  Sup_N_So_Far, Sup_OffShare_So_Far, Sup_OffDistinct_So_Far
      Backward-looking supplier history. Legitimate multi-sector suppliers
      sell 2-4 distinct products in their second sector (median 3); F4 actors
      reuse 1-2 wrong codes (median 1). "How many DISTINCT off-sector HSNs has
      this supplier used so far" separates them (AUROC ~0.88 at supplier
      level). Computed with expanding counts, so each row only sees invoices
      up to and including itself.

F3  Edge_Mult, Edge_On_Cycle3, Edge_Uniform_Cycle0, Edge_Uniform_Cycle2
      Edge_On_Cycle3: the supplier->buyer edge lies on a directed 3-cycle
        (37.6% of F3 vs 0.9% of Normal). Cycles of length 4-5 are NOT used:
        in a scale-free graph almost every edge lies on one (38.7% of F3 vs
        38.6% of Normal).
      Edge_Uniform_Cycle{0,2}: the edge lies on a 3-5 cycle in which every
        edge has the same invoice count (+/- tol). A ring passes every
        member in every round, so its edges carry equal volume.
      CAVEAT (state this in the report): exact equal counts is partly an
        artifact of how gst_generator_v2.py builds rings. tol=0 gives F1 0.93
        on F3 and is probably optimistic for real data; tol=2 (F1 0.72) is the
        more conservative variant, and the amount-similarity around a loop is
        the more realistic real-world signal. Report results with and
        without these two columns.
      These use the FULL-YEAR transaction graph (an offline annual-audit
      view, as in GST return reconciliation) and are only defined for the
      supplier-disjoint split in this version; for split_time they would need
      train-period-only counts.

Usage:
    from extra_features import add_extra_features, EXTRA_FEATURES
    df = add_extra_features(ds.df, train_mask=(ds.df[split_col] == "train"))
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

PRICE_FEATURES = ["Price_Ratio_P99", "Price_Pctile_In_Sector"]
SUPPLIER_HISTORY_FEATURES = ["Sup_N_So_Far", "Sup_OffShare_So_Far", "Sup_OffDistinct_So_Far"]
CYCLE_FEATURES = ["Edge_Mult", "Edge_On_Cycle3", "Edge_Uniform_Cycle0", "Edge_Uniform_Cycle2"]
EXTRA_FEATURES = PRICE_FEATURES + SUPPLIER_HISTORY_FEATURES + CYCLE_FEATURES


def _price_features(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    clean = df[train_mask & (df["Fraud_Class"] == "Normal")]
    ref = {s: np.sort(g["Unit_Price"].values) for s, g in clean.groupby("HSN_Sector")}
    ratio = np.ones(len(df)); pct = np.full(len(df), 0.5)
    sector = df["HSN_Sector"].values; price = df["Unit_Price"].values
    for s, sorted_prices in ref.items():
        idx = np.where(sector == s)[0]
        if len(idx) == 0:
            continue
        p99 = sorted_prices[int(0.99 * (len(sorted_prices) - 1))]
        ratio[idx] = price[idx] / max(p99, 1e-9)
        pct[idx] = np.searchsorted(sorted_prices, price[idx], side="right") / len(sorted_prices)
    return pd.DataFrame({"Price_Ratio_P99": ratio, "Price_Pctile_In_Sector": pct}, index=df.index)


def _supplier_history_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["Supplier_GSTIN", "HSN_Code", "Invoice_Date", "HSN_Sector_Mismatch"]].copy()
    d["_pos"] = np.arange(len(d))
    d = d.sort_values(["Supplier_GSTIN", "Invoice_Date", "_pos"], kind="stable")
    g = d.groupby("Supplier_GSTIN", sort=False)
    n_so_far = g.cumcount() + 1
    off_cum = g["HSN_Sector_Mismatch"].cumsum()
    off = d["HSN_Sector_Mismatch"] == 1
    first_off = off & ~d[off].duplicated(subset=["Supplier_GSTIN", "HSN_Code"]).reindex(d.index, fill_value=False)
    distinct = first_off.astype(int).groupby(d["Supplier_GSTIN"], sort=False).cumsum()
    out = pd.DataFrame({"Sup_N_So_Far": n_so_far.values,
                        "Sup_OffShare_So_Far": (off_cum / n_so_far).values,
                        "Sup_OffDistinct_So_Far": distinct.values}, index=d.index)
    return out.loc[df.index]


def _cycle_features(df: pd.DataFrame, lo: int = 10, hi: int = 60) -> pd.DataFrame:
    codes, uniq = pd.factorize(pd.concat([df["Supplier_GSTIN"], df["Buyer_GSTIN"]], ignore_index=True))
    n = len(uniq); u = codes[:len(df)]; v = codes[len(df):]
    mult = pd.Series(1, index=df.index).groupby([u, v]).transform("sum").values

    A = sp.csr_matrix((np.ones(len(df), dtype=np.float32), (u, v)), shape=(n, n)); A.data[:] = 1
    A2 = A @ A; A2.data[:] = 1
    on_c3 = (np.asarray(A2[v, u]).ravel() > 0)

    def uniform_cycle(tol):
        out = np.zeros(len(df), dtype=bool)
        for m in range(lo, hi + 1):
            target = mult == m
            if not target.any():
                continue
            sel = (mult >= m - tol) & (mult <= m + tol)
            Am = sp.csr_matrix((np.ones(sel.sum(), dtype=np.float32), (u[sel], v[sel])), shape=(n, n))
            Am.data[:] = 1
            Ak = Am.copy()
            for _ in (2, 3, 4):                       # cycle lengths 3, 4, 5
                Ak = Ak @ Am; Ak.data[:] = 1
                hit = np.asarray(Ak[v[target], u[target]]).ravel() > 0
                out[np.where(target)[0][hit]] = True
        return out

    return pd.DataFrame({"Edge_Mult": mult, "Edge_On_Cycle3": on_c3.astype(int),
                         "Edge_Uniform_Cycle0": uniform_cycle(0).astype(int),
                         "Edge_Uniform_Cycle2": uniform_cycle(2).astype(int)}, index=df.index)


def add_extra_features(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    """Return df with EXTRA_FEATURES added. train_mask marks the TRAIN rows used
    to calibrate the price benchmark (nothing else here reads labels)."""
    out = df.copy()
    for part in (_price_features(df, train_mask), _supplier_history_features(df), _cycle_features(df)):
        for c in part.columns:
            out[c] = part[c].values
    return out
