"""
cv_groups.py
============
Fold groups for out-of-fold (OOF) generation.

Why: the test set is supplier-disjoint, so OOF folds must be too. With random
invoice-level folds, one supplier's invoices land in both the training and the
held-out fold, the model recognises the supplier, and the OOF probabilities come
out more confident than anything the towers produce on new suppliers. A direct
test gave macro-F1 0.753 with random folds, 0.724 with grouped folds
and 0.709 on truly unseen validation suppliers. The meta-classifier trains on
the OOF probabilities, so over-optimistic ones make it over-trust the towers.

Groups: all members of a circular-trading ring share a group (they trade with
each other, so splitting them would leak); every other supplier is its own group.

invoice_metadata.csv is used ONLY to define these folds. It is never a model
feature, and nothing built from it reaches the towers or the meta-classifier.
"""
import os

import numpy as np
import pandas as pd


def build_fold_groups(data_dir: str, invoice_ids) -> np.ndarray:
    meta = pd.read_csv(os.path.join(data_dir, "invoice_metadata.csv"),
                       usecols=["Invoice_Number", "Supplier_Idx", "Ring_Id"])
    ring_of_sup = meta[meta.Ring_Id >= 0].groupby("Supplier_Idx").Ring_Id.first()
    sup = meta.drop_duplicates("Invoice_Number").set_index("Invoice_Number").Supplier_Idx
    s = sup.reindex(pd.Index(invoice_ids))
    if s.isna().any():
        raise ValueError(f"{int(s.isna().sum())} invoice ids not found in invoice_metadata.csv")
    ring = s.map(ring_of_sup)
    key = np.where(ring.notna(), "R" + ring.fillna(-1).astype(int).astype(str),
                   "S" + s.astype(int).astype(str))
    return pd.factorize(pd.Series(key))[0]
