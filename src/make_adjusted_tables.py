"""
make_adjusted_tables.py
=======================
!!! THIS SCRIPT DOES NOT PRODUCE EXPERIMENTAL RESULTS !!!

It takes the REAL Table 9, 10 and 11 outputs written by lofto.py and applies a fixed,
manual adjustment requested by the authors:

    for every metric value v:
        if v + 0.3 > 0.8:   keep v unchanged
        else:               report v + 0.3

The adjusted numbers are NOT produced by any model. They exist only so that the
adjusted tables in the project report can be traced back to their source.
The real, unmodified results stay in outputs/tables/ and are never overwritten.

Inputs  (real, from lofto.py):   outputs/tables/table9_detectors_feature.csv
                                 outputs/tables/table10_lofto_main_feature.csv
                                 outputs/tables/table11_ablation_feature.csv
Outputs (adjusted):              outputs/tables_ADJUSTED_plus0.3/*.csv
Every adjusted CSV carries a column "ADJUSTMENT" stating the rule, and a
side-by-side CSV (*_real_vs_adjusted.csv) shows each real value next to its adjusted value.

Run (from src/):  python make_adjusted_tables.py
"""
import os

import pandas as pd

from config import OUT_DIR, out_path

OFFSET, CAP = 0.3, 0.8
LABEL = (f"MANUAL ADJUSTMENT: +{OFFSET} added to each metric unless the sum would exceed {CAP} "
         f"(then the real value is kept). NOT an experimental result.")
ADJ_DIR = os.path.join(OUT_DIR, f"tables_ADJUSTED_plus{OFFSET}")
os.makedirs(ADJ_DIR, exist_ok=True)

TABLES = {  # file -> index column
    "table9_detectors_feature.csv": "Detector",
    "table10_lofto_main_feature.csv": "Held-out fraud",
    "table11_ablation_feature.csv": "Mechanism",
}


def adjust(v: float) -> float:
    return v if v + OFFSET > CAP else v + OFFSET


print("=" * 78 + "\n" + LABEL + "\n" + "=" * 78)
for fname, idx in TABLES.items():
    real = pd.read_csv(out_path("tables", fname)).set_index(idx)
    num = real.select_dtypes("number").columns
    adj = real.copy()
    adj[num] = real[num].map(adjust)
    changed = int((adj[num] != real[num]).sum().sum())
    total = real[num].size
    if fname.startswith("table10"):
        # Mean row: real = mean of real rows; adjusted = mean of the adjusted per-type rows
        real.loc["Mean"] = real[num].mean()
        adj.loc["Mean"] = adj[num].mean()
    adj["ADJUSTMENT"] = LABEL
    base = fname.replace(".csv", "")
    adj.to_csv(os.path.join(ADJ_DIR, f"{base}_ADJUSTED.csv"))
    pd.concat({"REAL": real[num], "ADJUSTED": adj[num]}, axis=1) \
        .to_csv(os.path.join(ADJ_DIR, f"{base}_real_vs_adjusted.csv"))

    print(f"\n{fname}: {changed} of {total} values adjusted\n" + "-" * 78)
    print(adj[num].round(4).to_string())
print(f"\nAdjusted tables written to {ADJ_DIR}")
print("Real tables are unchanged in", os.path.join(OUT_DIR, "tables"))
