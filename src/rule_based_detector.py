"""
rule_based_detector.py
=======================
A deterministic, fully-explainable "detector" for the fraud classes that
have a clean, checkable compliance rule behind them -- F6_Fake_GSTIN,
F9_GST_Mismatch, and (added after Tower 2) F5_Duplicate_Invoice -- to feed
into fusion alongside the learned towers (MLP, LSTM, GNN-proxy).

F5 ADDITION: every learned tower struggled with F5 (Tower 1=0.000,
Tower 3=0.010, Tower 2/LSTM=0.151 -- the LSTM got SOME signal since it's the
only tower that sees sequence context, but still weak). validate_v2.py's
oracle already showed a direct duplicate-lookup rule gets ~100% recall and
~62% precision -- clearly better than any tower achieved alone, so it's
added here too. Precision is meaningfully weaker than F6/F9's ~98%, so its
CONFIDENT level is set lower (0.60 vs 0.92) to reflect that genuine
uncertainty rather than overstating it to the fusion meta-classifier.

WHY THIS EXISTS
--------------------------------------
Tower 1 (MLP) was shown, via a controlled XGBoost-on-identical-features test
AND an independent sklearn.neural_network.MLPClassifier test, to be
structurally unable to exploit F6/F9's near-perfect single-feature signal
(a well-documented limitation of gradient-descent MLPs on sparse binary
indicators mixed with continuous features -- see Grinsztajn et al. 2022).
Rather than keep forcing a neural net to learn what a simple compliance
check already answers deterministically, this module adds that check as
its own "tower", consistent with the project's "Explainable AI" framing:
every flag this detector raises comes with a human-readable reason an
auditor could act on directly (ties into the report's own Future Work
section on audit-report generation).

Only F6 and F9 are implemented as hard rules here, specifically BECAUSE
validate_v2.py's recoverability oracle showed they are the only two classes
with BOTH high recall AND high precision from a single rule (~100%/~98%
each). Other classes (F7 Round Amount, F8 Excessive Discount, F4 HSN
Mismatch, F5 Duplicate) have high recall but weak precision as PURE rules
(many legitimate look-alikes -- bulk discounts, multi-sector suppliers,
recurring contracts) and are deliberately left to the learned towers, which
can combine the rule feature with everything else rather than overfiring.

OUTPUT FORMAT (matches every other tower, so it plugs directly into fusion)
-----------------------------------------------------------------------------
For each invoice: an 11-column probability-like vector in CLASS_NAMES order.
  - If a rule fires for class C: a CONFIDENT but not absolute distribution
    (0.92 on C, remainder split across the other 10) -- using <1.0 avoids
    handing the fusion meta-classifier a literal constant that could cause
    numerical issues, while still being clearly the dominant signal.
  - If no rule fires: a flat "no opinion" vector (1/11 each), so this
    detector injects no bias on invoices it has nothing to say about.

Run (from src/):
    python rule_based_detector.py                       # supplier-disjoint split (default)
    python rule_based_detector.py --split split_time    # temporal split (Tables 6/7)
"""
import argparse
import numpy as np
import pandas as pd

from config import DATA_DIR, CLASS_NAMES, NUM_CLASSES, out_path
from shared_preprocessing_v2 import DatasetV2
from evaluation import evaluate, save_eval

CONFIDENT = 0.92
CONFIDENT_F5 = 0.60          # lower: the F5 rule's precision (~62%) is much
                              # weaker than F6/F9's (~98%) -- see module docstring
F6_IDX = CLASS_NAMES.index("F6_Fake_GSTIN")
F9_IDX = CLASS_NAMES.index("F9_GST_Mismatch")
F5_IDX = CLASS_NAMES.index("F5_Duplicate_Invoice")
F5_WINDOW_DAYS = 21           # matches gst_generator_v2.py's F5_DELAY hard-tier upper bound


def _f5_duplicate_flags(df: pd.DataFrame) -> pd.Series:
    """
    BACKWARD-LOOKING ONLY (causally deployable): flags an invoice as a likely
    duplicate if an EARLIER invoice from the same supplier, to the same
    buyer, for the same HSN/quantity/price, exists within F5_WINDOW_DAYS.
    Does NOT look at later invoices (that would use future information a
    real system wouldn't have at the time this invoice arrives) -- this is
    deliberately a tighter, more honest check than validate_v2.py's
    diagnostic oracle, which looked both directions to measure
    recoverability in principle, not to be used as a live feature.
    """
    key_cols = ["Supplier_GSTIN", "Buyer_GSTIN", "HSN_Code", "Quantity", "Unit_Price"]
    d = df[["Invoice_Date"] + key_cols].copy()
    d["_orig_idx"] = df.index
    d = d.sort_values("Invoice_Date")
    prev_date = d.groupby(key_cols, sort=False)["Invoice_Date"].shift(1)
    gap_days = (d["Invoice_Date"] - prev_date).dt.days
    d["_dup"] = (gap_days >= 0) & (gap_days <= F5_WINDOW_DAYS)
    return d.set_index("_orig_idx")["_dup"].reindex(df.index).fillna(False)


def apply_rules(df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Returns (prob, reasons):
      prob    -- (n, NUM_CLASSES) array as described above
      reasons -- a DataFrame with one human-readable reason string per row
                 that fired a rule (empty string otherwise) -- this is the
                 "explainable" part: what an auditor would be shown.
    """
    n = len(df)
    prob = np.full((n, NUM_CLASSES), 1.0 / NUM_CLASSES, dtype=np.float32)
    reason = pd.Series("", index=df.index, dtype=object)

    # ── F6 rule: buyer GSTIN fails checksum, isn't in the registry, or was
    #    cancelled before this invoice's date -- the exact mechanism F6 was
    #    built around (see gst_generator_v2.py and shared_preprocessing_v2's
    #    Buyer_GSTIN_Suspect feature, which this rule reuses directly).
    f6_fire = df["Buyer_GSTIN_Suspect"] == 1
    prob[f6_fire.values, :] = (1 - CONFIDENT) / (NUM_CLASSES - 1)
    prob[f6_fire.values, F6_IDX] = CONFIDENT
    reason.loc[f6_fire & (df["Buyer_Checksum_Valid"] == 0)] = \
        "Buyer GSTIN fails checksum validation"
    reason.loc[f6_fire & (df["Buyer_Checksum_Valid"] == 1) & (df["Buyer_In_Registry"] == 0)] = \
        "Buyer GSTIN not found in registry"
    reason.loc[f6_fire & (df["Buyer_Was_Cancelled"] == 1)] = \
        "Buyer GSTIN registration was cancelled before this invoice's date"

    # ── F9 rule: tax rate on the invoice doesn't match the HSN code's
    #    official rate, OR the CGST+SGST/IGST split is wrong for the
    #    supplier-buyer state pair. An invoice could in principle fire both
    #    F6 and F9; F6 is checked first above and is NOT overwritten here
    #    (a suspect GSTIN is judged the more actionable finding for an
    #    auditor) -- only rows that did NOT already fire F6 are eligible.
    f9_fire = (~f6_fire) & ((df["Rate_Mismatch"] > 0.005) | (df["Expected_Split_Violation"] == 1))
    prob[f9_fire.values, :] = (1 - CONFIDENT) / (NUM_CLASSES - 1)
    prob[f9_fire.values, F9_IDX] = CONFIDENT
    reason.loc[f9_fire & (df["Rate_Mismatch"] > 0.005)] = \
        "Tax rate does not match the HSN code's official GST rate"
    reason.loc[f9_fire & (df["Expected_Split_Violation"] == 1)] = \
        "CGST/SGST vs IGST split is wrong for this supplier-buyer state pair"

    # ── F5 rule: an earlier invoice from this supplier, to the same buyer,
    #    for the same HSN/quantity/price, exists within F5_WINDOW_DAYS. Only
    #    applied to rows that didn't already fire F6/F9 (cascading precedence,
    #    same convention as F9 above) -- in practice this rarely overlaps
    #    anyway, since F5's generator mechanism copies a prior LEGITIMATE
    #    invoice's buyer/HSN/price, so the copied buyer GSTIN is normally
    #    valid, not GSTIN-suspect.
    f5_fire = (~f6_fire) & (~f9_fire) & _f5_duplicate_flags(df)
    prob[f5_fire.values, :] = (1 - CONFIDENT_F5) / (NUM_CLASSES - 1)
    prob[f5_fire.values, F5_IDX] = CONFIDENT_F5
    reason.loc[f5_fire] = (
        f"Matches an earlier invoice from this supplier to the same buyer "
        f"(same HSN, quantity, price) within {F5_WINDOW_DAYS} days")

    return prob, reason.to_frame("Rule_Reason")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split_supplier",
                    choices=["split_supplier", "split_time"],
                    help="which split strategy to run on (determines output filenames)")
    args = ap.parse_args()
    split_col = args.split

    print("\n" + "=" * 60)
    print("  RULE-BASED COMPLIANCE DETECTOR (F5 / F6 / F9)")
    print(f"  split = {split_col}")
    print("=" * 60)

    ds = DatasetV2(DATA_DIR, split_col=split_col)
    # Only needs the registry/HSN-derived tabular features -- no graph, no
    # training. Still go through tabular_splits() so the output aligns with
    # the same train/val/test rows every other tower produces.
    train_df, val_df, test_df = ds.tabular_splits(split_col=split_col)

    for name, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        prob, reasons = apply_rules(frame)
        out = pd.DataFrame(prob, columns=[f"RULE_{c}" for c in CLASS_NAMES])
        out.insert(0, "Invoice_Number", frame["Invoice_Number"].values)
        out["true_label"] = frame["label_encoded"].values
        out["Rule_Reason"] = reasons["Rule_Reason"].values
        out.to_csv(out_path("probabilities", f"rule_based_{split_col}_{name}_probabilities.csv"),
                   index=False)
        fired = (reasons["Rule_Reason"] != "").sum()
        print(f"  {name}: {len(out):,} rows, rule fired on {fired:,} "
              f"({fired/len(out)*100:.2f}%)")

    print("\nTest-set evaluation (rule-based detector ALONE):")
    test_prob, test_reasons = apply_rules(test_df)
    res = evaluate(test_df["label_encoded"].values, test_prob, CLASS_NAMES)
    save_eval(res, out_path("towers"), f"rule_based_{split_col}")

    print("\nSample fired reasons:")
    sample = test_reasons[test_reasons["Rule_Reason"] != ""].head(5)
    for idx, row in sample.iterrows():
        inv = test_df.loc[idx, "Invoice_Number"]
        print(f"  {inv}: {row['Rule_Reason']}")

    print("\n  Rule-based detector complete.\n")


if __name__ == "__main__":
    main()
