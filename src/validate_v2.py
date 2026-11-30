"""
validate_v2.py -- real validation of a v2 dataset (nothing is hard-coded to PASS)
=================================================================================
Part 1  Realism & compliance tests on CLEAN invoices (T1-T11)
Part 2  Design checks: class balance, seasonality parity, shortcut audit (T12-T14)
Part 3  Recoverability oracles: for each class, does a simple rule that a domain
        expert could write recover the label? (proves the mechanism exists in the data)
Part 4  Difficulty check: a shallow decision tree on single-invoice features
Part 5  Table 1: class counts under the supplier-disjoint and temporal splits

Usage:  python validate_v2.py --dir data_v2
Writes: <dir>/validation_report.md
"""
import argparse
import re

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_RE = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
CLASSES = ["F1_Fake_Invoice", "F2_Inflated_Value", "F3_Circular_Trading", "F4_HSN_Mismatch",
           "F5_Duplicate_Invoice", "F6_Fake_GSTIN", "F7_Round_Amount", "F8_Excessive_Discount",
           "F9_GST_Mismatch", "Temporal_Hit_and_Run"]
SECTOR_PRICE_MAX = {"Electronics": 150000, "Textiles": 10000, "Pharmaceuticals": 5000, "Automobile": 50000,
                    "Construction": 100000, "Food Processing": 10000, "Furniture": 200000, "Chemicals": 50000}


def check_char(g14):
    t = 0
    for i, ch in enumerate(g14):
        p = CHARS.index(ch) * (1 if i % 2 == 0 else 2)
        t += p // 36 + p % 36
    return CHARS[(36 - t % 36) % 36]


def valid_checksum(g):
    return bool(GSTIN_RE.match(g)) and g[14] == check_char(g[:14])


def load(d):
    led = pd.read_csv(f"{d}/raw_gst_ledger.csv", dtype={"HSN_Code": str})
    lab = pd.read_csv(f"{d}/ground_truth_labels.csv", keep_default_na=False)  # "None" is a real label
    reg = pd.read_csv(f"{d}/gstin_registry.csv")
    hsn = pd.read_csv(f"{d}/hsn_rate_table.csv", dtype={"HSN_Code": str})
    spl = pd.read_csv(f"{d}/splits.csv")
    meta = pd.read_csv(f"{d}/invoice_metadata.csv")
    df = (led.merge(lab, on="Invoice_Number").merge(spl, on="Invoice_Number")
             .merge(meta[["Invoice_Number", "Supplier_Idx", "Actor_Role"]], on="Invoice_Number")
             .merge(hsn.rename(columns={"Sector": "HSN_Sector"}), on="HSN_Code", how="left"))
    df["Invoice_Date"] = pd.to_datetime(df["Invoice_Date"])
    df["Class"] = df["Fraud_Typology"]
    df["Buyer_State"] = df.Buyer_GSTIN.str[:2]
    df["Supplier_State"] = df.Supplier_GSTIN.str[:2]
    df["Intra"] = df.Buyer_State == df.Supplier_State
    df["Tax_Ratio"] = (df.CGST + df.SGST + df.IGST) / df.Taxable_Value
    df["Disc_Ratio"] = df.Discount_Amt / (df.Quantity * df.Unit_Price)
    df["Month_End"] = (df.Invoice_Date.dt.day >= 25).astype(int)
    return df, reg


def main(d):
    df, reg = load(d)
    clean = df[df.Class == "None"]
    R = []          # (id, name, value, PASS/FAIL)
    md = [f"# Validation report for `{d}`\n", f"Invoices: {len(df):,} | fraud share: {(df.Class != 'None').mean()*100:.1f}%\n"]

    # ------------------------------------------------------------------ Part 1
    R.append(("T1", "Value distribution right-skewed", f"skew={skew(clean.Total_Value):.2f}, mean/median={clean.Total_Value.mean()/clean.Total_Value.median():.2f}",
              skew(clean.Total_Value) > 0 and clean.Total_Value.mean() > clean.Total_Value.median()))
    fd = clean.Total_Value.astype(str).str.extract(r"([1-9])")[0].astype(int)
    obs = fd.value_counts(normalize=True).sort_index().reindex(range(1, 10), fill_value=0).values
    mad = np.mean(np.abs(obs - np.log10(1 + 1 / np.arange(1, 10))))
    R.append(("T2", "Benford's law (MAD < 0.012)", f"MAD={mad:.4f}", mad < 0.012))
    cents = (clean.Taxable_Value * 100).round().astype(np.int64)
    r1k, r10k = (cents % 100000 == 0).mean() * 100, (cents % 1000000 == 0).mean() * 100
    R.append(("T3", "Round-number bias in clean invoices", f"%1000={r1k:.2f}%, %10000={r10k:.2f}%", r1k < 5 and r10k < 1))
    arith = np.isclose(df.Taxable_Value + df.CGST + df.SGST + df.IGST, df.Total_Value, atol=0.05).mean() * 100
    R.append(("T4", "Arithmetic: taxable+taxes=total (all rows)", f"{arith:.2f}%", arith > 99.9))
    rate_ok = (np.abs(clean.Tax_Ratio - clean.GST_Rate_Pct / 100) < 0.002).mean() * 100
    R.append(("T5", "Clean invoices use the HSN's official rate", f"{rate_ok:.2f}%", rate_ok > 99.5))
    struct_ok = np.where(clean.Intra, clean.IGST == 0, (clean.CGST == 0) & (clean.SGST == 0)).mean() * 100
    R.append(("T6", "Clean invoices: correct CGST+SGST vs IGST split", f"{struct_ok:.2f}%", struct_ok > 99.5))
    q1, q3 = clean.groupby("Business_Sector").Unit_Price.transform(lambda s: s.quantile(.25)), clean.groupby("Business_Sector").Unit_Price.transform(lambda s: s.quantile(.75))
    out = ((clean.Unit_Price < q1 - 3 * (q3 - q1)) | (clean.Unit_Price > q3 + 3 * (q3 - q1))).mean() * 100
    R.append(("T7", "Price outliers per sector < 10%", f"{out:.2f}%", out < 10))
    sc = df.Supplier_State.value_counts(normalize=True)
    R.append(("T8", "Geographic diversity (max state < 50%, > 10 states)", f"max={sc.max()*100:.1f}%, states={len(sc)}", sc.max() < .5 and len(sc) > 10))
    fmt_s = df.Supplier_GSTIN.map(lambda g: bool(GSTIN_RE.match(g))).mean() * 100
    fmt_b = df.Buyer_GSTIN.map(lambda g: bool(GSTIN_RE.match(g))).mean() * 100
    R.append(("T9", "GSTIN 15-char format (supplier / buyer)", f"{fmt_s:.2f}% / {fmt_b:.2f}%", fmt_s == 100 and fmt_b == 100))
    chk_s = df.Supplier_GSTIN.map(valid_checksum).mean() * 100
    chk_b_clean = clean.Buyer_GSTIN.map(valid_checksum).mean() * 100
    R.append(("T10", "GSTIN checksum valid: suppliers / clean buyers", f"{chk_s:.2f}% / {chk_b_clean:.2f}%", chk_s == 100 and chk_b_clean == 100))
    regs = reg.set_index("GSTIN")
    in_reg_s = df.Supplier_GSTIN.isin(regs.index).mean() * 100
    in_reg_b = clean.Buyer_GSTIN.isin(regs.index).mean() * 100
    R.append(("T11", "Suppliers / clean buyers present in registry", f"{in_reg_s:.2f}% / {in_reg_b:.2f}%", in_reg_s == 100 and in_reg_b == 100))

    # ------------------------------------------------------------------ Part 2
    cnt = df.Class.value_counts()
    min_share = min(cnt.get(c, 0) for c in CLASSES) / len(df) * 100
    fraud_share = (df.Class != "None").mean() * 100
    R.append(("T12", "Fraud share 8-20% and every class >= 0.4% of data", f"fraud={fraud_share:.1f}%, min class={min_share:.2f}%", 8 <= fraud_share <= 20 and min_share >= 0.4))
    me = df.groupby("Class").Month_End.mean()
    dev = (me.drop("None") / me["None"] - 1).abs()
    R.append(("T13", "Seasonality parity: month-end share of every fraud class within 25% of clean", f"max deviation={dev.max()*100:.1f}% ({dev.idxmax()})", dev.max() < 0.25))
    g = df.groupby("Supplier_GSTIN")
    sup = pd.DataFrame({"n": g.size(), "me": g.Month_End.mean(), "nb": g.Buyer_GSTIN.nunique(), "nh": g.HSN_Code.nunique(),
                        "role": g.Actor_Role.first()})

    def audit(sub):
        y = (sub.role != "normal").astype(int)
        p = cross_val_predict(RandomForestClassifier(200, min_samples_leaf=5, n_jobs=-1, random_state=0),
                              sub[["n", "me", "nb", "nh"]], y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        return roc_auc_score(y, p)
    auc = audit(sup[sup.role.isin(["normal", "single_scheme", "ring"])])
    auc_all = audit(sup)
    R.append(("T14", "Shortcut audit: activity stats (invoice count, month-end share, #buyers, #HSN) cannot identify single-scheme/ring actors (AUROC < 0.65)",
              f"AUROC={auc:.3f} (info: incl. shells & hit-and-run = {auc_all:.3f}; their short lifetimes are part of the mechanism)", auc < 0.65))

    md += ["\n## Tests\n", "| ID | Test | Result | Status |", "|---|---|---|---|"]
    md += [f"| {i} | {n} | {v} | {'PASS' if ok else '**FAIL**'} |" for i, n, v, ok in R]

    # ------------------------------------------------------------------ Part 3 oracles
    inv_flag = {}
    b_valid = df.Buyer_GSTIN.map(valid_checksum)
    b_reg = df.Buyer_GSTIN.isin(regs.index)
    canc = df.Buyer_GSTIN.map(pd.to_datetime(regs.Cancellation_Date.replace("", np.nan), errors="coerce"))
    inv_flag["F6_Fake_GSTIN"] = ~b_valid | ~b_reg | (canc.notna() & (df.Invoice_Date > canc))
    inv_flag["F9_GST_Mismatch"] = (np.abs(df.Tax_Ratio - df.GST_Rate_Pct / 100) > 0.002) | np.where(df.Intra, df.IGST != 0, df.CGST != 0)
    key = ["Supplier_GSTIN", "Buyer_GSTIN", "HSN_Code", "Quantity", "Unit_Price"]
    dd = df.sort_values("Invoice_Date")
    prev = dd.groupby(key).Invoice_Date.diff().dt.days
    nxt = dd.groupby(key).Invoice_Date.diff(-1).dt.days.abs()
    dup = ((prev <= 21) | (nxt <= 21)).reindex(df.index).fillna(False)
    inv_flag["F5_Duplicate_Invoice"] = dup
    inv_flag["F7_Round_Amount"] = ((df.Taxable_Value * 100).round().astype(np.int64) % 10000 == 0) & (df.Discount_Amt == 0)
    inv_flag["F8_Excessive_Discount"] = df.Disc_Ratio > 0.15
    prim = df.Business_Sector
    inv_flag["F4_HSN_Mismatch"] = df.HSN_Sector != prim
    inv_flag["F2_Inflated_Value"] = df.Unit_Price > df.Business_Sector.map(SECTOR_PRICE_MAX)
    inbound = df.Buyer_GSTIN.value_counts()
    first = df.groupby("Supplier_GSTIN").Invoice_Date.transform("min")
    age = (first - df.Supplier_GSTIN.map(pd.to_datetime(regs.Registration_Date))).dt.days
    inv_flag["F1_Fake_Invoice"] = (df.Supplier_GSTIN.map(inbound).fillna(0) == 0) & (age < 400)
    rules = {"F1_Fake_Invoice": "supplier never appears as a buyer AND registered < 400 days before first sale",
             "F2_Inflated_Value": "unit price above the sector's maximum",
             "F4_HSN_Mismatch": "HSN's sector != supplier's sector",
             "F5_Duplicate_Invoice": "same supplier/buyer/HSN/qty/price within 21 days (precision = pairs)",
             "F6_Fake_GSTIN": "bad checksum OR not in registry OR registration cancelled at invoice date",
             "F7_Round_Amount": "taxable value multiple of 100 and no discount",
             "F8_Excessive_Discount": "discount > 15%",
             "F9_GST_Mismatch": "rate != HSN's official rate OR wrong CGST/SGST vs IGST split"}
    md += ["\n## Recoverability oracles (can a simple expert rule find the fraud?)\n",
           "| Class | Rule | Recall | Precision |", "|---|---|---|---|"]
    for c, rule in rules.items():
        f, t = inv_flag[c].astype(bool), df.Class == c
        rec, prec = (f & t).sum() / max(t.sum(), 1), (f & t).sum() / max(f.sum(), 1)
        md.append(f"| {c} | {rule} | {rec*100:.1f}% | {prec*100:.1f}% |")
    md.append("| F3_Circular_Trading | needs graph cycles + amount matching (Tower 3) | n/a | n/a |")
    md.append("| Temporal_Hit_and_Run | needs supplier time series (Tower 2) | n/a | n/a |")
    md.append("\nHigh recall shows the mechanism exists in the data; imperfect precision comes from deliberate legitimate "
              "look-alikes (multi-sector suppliers, bulk discounts, round-price decoys, recurring contracts, new businesses).\n")

    # ------------------------------------------------------------------ Part 4 difficulty
    X = pd.DataFrame({"Quantity": df.Quantity, "Unit_Price": df.Unit_Price, "Disc_Ratio": df.Disc_Ratio,
                      "Tax_Ratio": df.Tax_Ratio, "IGST_only": (df.IGST > 0).astype(int), "HSN": df.HSN_Code.astype(int),
                      "LogTaxable": np.log1p(df.Taxable_Value), "Round100": ((df.Taxable_Value * 100).round().astype(np.int64) % 10000 == 0).astype(int),
                      "Round1000": ((df.Taxable_Value * 100).round().astype(np.int64) % 100000 == 0).astype(int), "MonthEnd": df.Month_End})
    tr, te = df.split_supplier == "train", df.split_supplier == "test"
    dt = DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=0).fit(X[tr], df.Class[tr])
    pred = dt.predict(X[te])
    f1 = f1_score(df.Class[te], pred, average=None, labels=CLASSES)
    md += ["\n## Difficulty check: depth-6 decision tree on single-invoice features (train suppliers -> test suppliers)\n",
           "| Class | F1 |", "|---|---|"] + [f"| {c} | {v:.3f} |" for c, v in zip(CLASSES, f1)]
    md.append(f"\nMacro-F1 (fraud classes): {f1.mean():.3f}. Any class near 1.0 would be a trivial shortcut; classes near 0 "
              "(duplicates, fake GSTIN, circular, hit-and-run) need registry lookups, history or graph context by design.\n")

    # ------------------------------------------------------------------ Part 5 table 1
    def tab(col):
        t = pd.crosstab(df.Class, df[col]).reindex(columns=["train", "val", "test"], fill_value=0)
        t["total"] = t.sum(axis=1)
        t["% of data"] = (t.total / t.total.sum() * 100).round(2)
        return t
    md += ["\n## Table 1a: class counts, supplier-disjoint split\n", tab("split_supplier").to_markdown(),
           "\n\n## Table 1b: class counts, temporal split (first 70% / next 15% / last 15% of days)\n", tab("split_time").to_markdown(), ""]

    text = "\n".join(md)
    open(f"{d}/validation_report.md", "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    main(ap.parse_args().dir)
