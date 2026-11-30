"""
make_table4.py
==============
Table 4 -- Error analysis of the fraud classes, derived from the score-fusion confusion
matrix on the supplier-disjoint test set (no retraining).

For each true fraud class: % predicted as Normal, the most common WRONG fraud class and
its %, and % classified correctly.

Prerequisite: fusion.py --split split_supplier --calibrate
Run (from src/):  python make_table4.py
"""
import pandas as pd

from config import CLASS_NAMES, out_path

cm = pd.read_csv(out_path("tables", "fusion_split_supplier_confusion_matrix.csv"), index_col=0)
cm = cm.loc[CLASS_NAMES, CLASS_NAMES]
rows = []
for c in CLASS_NAMES[1:]:
    r = cm.loc[c]
    n = r.sum()
    wrong = r.drop([c, "Normal"])
    top = wrong.idxmax() if wrong.max() > 0 else "-"
    rows.append({"True fraud class": c,
                 "Predicted as Normal (%)": 100 * r["Normal"] / n,
                 "Most common wrong fraud class": top,
                 "Wrong fraud class (%)": 100 * (wrong.max() / n if wrong.max() > 0 else 0.0),
                 "Correctly classified (%)": 100 * r[c] / n,
                 "Support": int(n)})
t4 = pd.DataFrame(rows)
t4.to_csv(out_path("tables", "table4_error_analysis.csv"), index=False)
print(t4.round(2).to_string(index=False))
