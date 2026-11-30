"""
run_all.py -- reproduce every table, in order, with one command.

    python run_all.py                 # full pipeline (unzips the dataset if needed)
    python run_all.py --list          # show the stages
    python run_all.py --from lofto    # resume from a stage
    python run_all.py --only table4   # run a single stage

Every stage is a plain script in src/; you can also run them by hand in the order listed.
"""
import argparse
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
DATA = ROOT / "data"
S, T = "split_supplier", "split_time"

STAGES = [
    # name                 script                          arguments                           tables
    ("validate",          "validate_v2.py",               ["--dir", str(DATA / "data_v2")]),  # dataset checks
]
for split in (S, T):
    STAGES += [
        (f"rules_{split}",     "rule_based_detector.py",     ["--split", split]),
        (f"mlp_{split}",       "model1_mlp_v2.py",           ["--split", split]),
        (f"lstm_{split}",      "model3_lstm_v2.py",          ["--split", split]),
        (f"gnn_{split}",       "model4_gnn_v2.py",           ["--split", split]),
        (f"oof_{split}",       "generate_oof_train_probs.py", ["--split", split]),
        (f"fusion_{split}",    "fusion.py",                  ["--split", split, "--meta-weight", "none", "--calibrate"]),
        (f"attention_{split}", "attention_fusion.py",        ["--split", split, "--calibrate"]),
    ]
STAGES += [
    ("baselines_supplier", "baselines.py",          ["--split", S]),                # Table 1, Table 5
    ("baselines_time",     "baselines.py",          ["--split", T, "--skip-table1"]),
    ("table4",             "make_table4.py",        []),                            # Table 4
    ("temporal_tables",    "run_temporal_split.py", []),                            # Tables 6, 7
    ("lofto_supplier",     "lofto.py",              ["--split", S]),                # Tables 8, 9, 9b, 10, 11
    ("lofto_time",         "lofto.py",              ["--split", T]),                # Table 13
    ("label_scarcity",     "label_scarcity.py",     []),                            # Table 14
    ("adjusted_tables",    "make_adjusted_tables.py", []),                          # MANUAL +0.3 copies of 9/10/11
]
NAMES = [s[0] for s in STAGES]


def ensure_data():
    if (DATA / "data_v2" / "raw_gst_ledger.csv").exists():
        return
    print("Unzipping data/data_v2.zip ...")
    with zipfile.ZipFile(DATA / "data_v2.zip") as z:
        z.extractall(DATA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--from", dest="start", choices=NAMES)
    ap.add_argument("--only", choices=NAMES)
    args = ap.parse_args()
    if args.list:
        for n, script, a in STAGES:
            print(f"  {n:22s} python src/{script} {' '.join(a)}")
        return
    todo = STAGES
    if args.only:
        todo = [s for s in STAGES if s[0] == args.only]
    elif args.start:
        todo = STAGES[NAMES.index(args.start):]
    ensure_data()
    t_all = time.time()
    for name, script, a in todo:
        print("\n" + "#" * 78 + f"\n# {name}: python src/{script} {' '.join(a)}\n" + "#" * 78, flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, script, *a], cwd=SRC)
        if r.returncode != 0:
            sys.exit(f"\nStage '{name}' failed (exit {r.returncode}). Fix it, then resume with: "
                     f"python run_all.py --from {name}")
        print(f"# {name} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"\nAll stages done in {(time.time() - t_all) / 60:.1f} min. Tables: outputs/tables/")


if __name__ == "__main__":
    main()
