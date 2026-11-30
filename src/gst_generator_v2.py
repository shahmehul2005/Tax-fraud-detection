"""
gst_generator_v2.py  --  Mechanism-based synthetic GST invoice generator
========================================================================
Every fraud class has a real, recoverable mechanism (see MECHANISMS below).
Labels are INVOICE-level: only invoices that actually carry a scheme are labelled
fraud; fraud actors also issue normal-looking "camouflage" invoices.
Each scheme instance has a difficulty (easy / medium / hard) so that classes
overlap with normal data and nothing is trivially 100% separable.

Outputs (in --out):
  raw_gst_ledger.csv       invoice ledger (same columns as v1)
  ground_truth_labels.csv  Invoice_Number, Step, Is_Fraud, Fraud_Typology
  gstin_registry.csv       side table: GSTIN, State_Code, Status, Registration/Cancellation date
  hsn_rate_table.csv       side table: HSN -> sector -> official (synthetic) GST rate
  splits.csv               Invoice_Number, split_supplier (disjoint suppliers), split_time
  invoice_metadata.csv     HIDDEN ground truth (actor role, scheme, difficulty, ring id).
                           NEVER use as a model feature -- for analysis/validation only.
  config.json              parameters used (reproducibility)

MECHANISMS
  F1 Fake Invoice   shell supplier: recently registered, (almost) no purchases of its own,
                    large sales to a few buyers
  F2 Inflated Value price x 1.3-4 vs the sector's normal range
  F3 Circular Trade ring of 3-5 firms in ONE sector passes near-identical goods around a
                    loop: sector-consistent unit prices that decay a few % per hop, fast
                    hops (3-10 days), and per-hop dropout so edge counts differ between
                    rings (v2.1; v2.0 had unit price = total/independent qty, putting ring
                    prices far outside the sector range, and every ring completed every
                    round, giving exactly equal edge counts -- both were artifacts).
  (decoys)          LEGITIMATE trading groups of 3-4 firms with stable contract prices and
                    a slow (12-30 day) cadence also form cycles and are labelled Normal.
  F4 HSN Mismatch   HSN taken from a different sector than the supplier's
  F5 Duplicate      near-copy of an earlier invoice of the same supplier, new number
  F6 Fake GSTIN     buyer GSTIN with bad checksum / not in registry / cancelled registration
  F7 Round Amount   round prices and quantities (multiples of 100 / 500 / 1000)
  F8 Exc. Discount  discount 15-85 %
  F9 GST Mismatch   rate differs from the HSN's official rate, or wrong CGST+SGST/IGST split
  HR Hit-and-Run    new registration, 2-4 month ramp-up, 1-2 month spike (value x2-5,
                    frequency x2-3), then stops. ONLY spike invoices are labelled.

Run:  python gst_generator_v2.py --out data_v2 --n-companies 10000 --days 365 --seed 42
"""
import argparse
import json
import os
from dataclasses import dataclass, asdict

import networkx as nx
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- constants
CLASSES = ["None", "F1_Fake_Invoice", "F2_Inflated_Value", "F3_Circular_Trading",
           "F4_HSN_Mismatch", "F5_Duplicate_Invoice", "F6_Fake_GSTIN",
           "F7_Round_Amount", "F8_Excessive_Discount", "F9_GST_Mismatch",
           "Temporal_Hit_and_Run"]
ROLES = ["normal", "single_scheme", "ring", "shell", "hit_and_run"]
NORMAL, SINGLE, RING, SHELL, HITRUN = range(5)
DIFFS = ["easy", "medium", "hard"]

SECTORS = {
    "Electronics":     {"hsn": ["8471", "8517", "8528", "8415"], "price": (5000, 150000), "desc": "Electronic Devices/Components"},
    "Textiles":        {"hsn": ["5208", "5007", "6203"],         "price": (100, 10000),   "desc": "Fabric/Apparel"},
    "Pharmaceuticals": {"hsn": ["3003", "3004"],                 "price": (10, 5000),     "desc": "Medical Supplies/Drugs"},
    "Automobile":      {"hsn": ["2710", "8507", "4011"],         "price": (500, 50000),   "desc": "Auto Parts/Lubricants"},
    "Construction":    {"hsn": ["2523", "7214", "6907"],         "price": (200, 100000),  "desc": "Building Materials"},
    "Food Processing": {"hsn": ["1006", "1507", "0904"],         "price": (50, 10000),    "desc": "Processed Food/Spices"},
    "Furniture":       {"hsn": ["9401", "9403"],                 "price": (2000, 200000), "desc": "Commercial/Residential Furniture"},
    "Chemicals":       {"hsn": ["2707", "3506", "3204"],         "price": (100, 50000),   "desc": "Industrial Chemicals/Dyes"},
}
SECTOR_NAMES = list(SECTORS)
S = len(SECTOR_NAMES)
STATES = ["03", "04", "06", "07", "08", "09", "10", "19", "20", "21", "22", "23",
          "24", "27", "29", "32", "33", "36"]
SLABS = np.array([5, 12, 18, 28])            # GST slabs (%)
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LETTERS = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))

# difficulty-dependent parameters (index 0=easy, 1=medium, 2=hard)
DIFF_P = np.array([0.3, 0.4, 0.3])
F2_MULT = np.array([(3.0, 4.0), (1.8, 3.0), (1.3, 1.8)])
F8_DISC = np.array([(0.60, 0.85), (0.30, 0.60), (0.15, 0.30)])
SHELL_MULT = np.array([(2.0, 3.5), (1.2, 2.0), (1.0, 1.0)])
HR_MULT = np.array([(4.0, 5.0), (3.0, 4.0), (2.0, 3.0)])
HR_FREQ = np.array([3.0, 3.0, 2.0])
F5_DELAY = np.array([(0, 0), (1, 7), (5, 20)])
F7_UNIT = np.array([1000, 500, 100])
RING_DECAY = np.array([0.02, 0.06, 0.15])
RING_GAP = np.array([3, 6, 10])
RING_DROP = np.array([0.03, 0.10, 0.20])   # per-hop prob. an invoice is NOT issued in a round
SINGLE_SCHEMES = [2, 4, 5, 6, 7, 8, 9]       # class ids handled by single-scheme actors


@dataclass
class Config:
    n_companies: int = 10000
    days: int = 365
    seed: int = 42
    ba_m: int = 3
    start_date: str = "2024-01-01"
    frac_single: float = 0.20      # single-scheme fraud actors
    frac_ring: float = 0.035       # members of circular-trading rings
    frac_legit_cycles: float = 0.04  # members of LEGITIMATE trading groups (cyclic look-alikes)
    frac_shell: float = 0.02       # shell suppliers (F1)
    frac_hitrun: float = 0.025     # hit-and-run actors
    frac_new_biz: float = 0.05     # legitimate new businesses (decoys for shells / HR)
    frac_ceased: float = 0.03      # legitimate businesses that cease (decoys; registry cancelled)
    frac_secondary: float = 0.10   # legit multi-sector suppliers (decoys for F4)
    activity_mu: float = 0.09      # mean invoices/company/day
    month_end_mult: float = 2.5    # GST-deadline seasonality, applied to ALL actors
    q_low: float = 0.25            # share of a single-scheme actor's invoices carrying the scheme
    q_high: float = 0.60
    split_probs: tuple = (0.70, 0.15, 0.15)


# --------------------------------------------------------------------------- GSTIN helpers
def gstin_check_char(g14: str) -> str:
    total = 0
    for i, ch in enumerate(g14):
        p = CHARS.index(ch) * (1 if i % 2 == 0 else 2)
        total += p // 36 + p % 36
    return CHARS[(36 - total % 36) % 36]


def make_gstin(rng, state, used=None):
    while True:
        pan = ("".join(rng.choice(LETTERS, 3)) + rng.choice(list("CCCFFPH")) +
               rng.choice(LETTERS) + str(int(rng.integers(0, 10000))).zfill(4) + rng.choice(LETTERS))
        g14 = f"{state}{pan}{rng.choice(list('1112345'))}Z"
        g = g14 + gstin_check_char(g14)
        if used is None or g not in used:
            if used is not None:
                used.add(g)
            return g


def month_end_weights(dates, mult):
    w = np.where(dates.day >= 25, mult, 1.0)
    return w / w.sum()


# --------------------------------------------------------------------------- money
def compute_money(qty, price, disc_rate, slab_idx, intra, flip):
    base = np.round(qty * price, 2)
    disc = np.round(base * disc_rate, 2)
    taxable = np.round(base - disc, 2)
    rate = SLABS[slab_idx] / 100.0
    use_igst = (~intra) ^ flip
    half = np.round(taxable * rate / 2, 2)
    cgst = np.where(use_igst, 0.0, half)
    sgst = np.where(use_igst, 0.0, half)
    igst = np.where(use_igst, np.round(taxable * rate, 2), 0.0)
    total = np.round(taxable + cgst + sgst + igst, 2)
    return disc, taxable, cgst, sgst, igst, total


# --------------------------------------------------------------------------- main build
def build(cfg: Config):
    rng = np.random.default_rng(cfg.seed)
    n, days = cfg.n_companies, cfg.days
    dates = pd.date_range(cfg.start_date, periods=days)
    mmult = np.where(dates.day >= 25, cfg.month_end_mult, 1.0)
    print(f"[1/6] companies & graph (n={n}, days={days}) ...")

    # ---- HSN tables
    hsn_list, hsn_sector = [], []
    for si, s in enumerate(SECTOR_NAMES):
        for h in SECTORS[s]["hsn"]:
            hsn_list.append(h)
            hsn_sector.append(si)
    hsn_sector = np.array(hsn_sector)
    hrng = np.random.default_rng(123)
    hsn_slab = hrng.choice(4, size=len(hsn_list), p=[0.2, 0.3, 0.35, 0.15])
    sec_hsn = np.full((S, 4), -1)
    sec_cnt = np.zeros(S, int)
    for hid, si in enumerate(hsn_sector):
        sec_hsn[si, sec_cnt[si]] = hid
        sec_cnt[si] += 1
    pmin = np.array([SECTORS[s]["price"][0] for s in SECTOR_NAMES], float)
    pmax = np.array([SECTORS[s]["price"][1] for s in SECTOR_NAMES], float)

    def draw_hsn(sec):
        return sec_hsn[sec, (rng.random(len(sec)) * sec_cnt[sec]).astype(int)]

    # ---- company attributes
    state = rng.choice(STATES, n)
    sec1 = rng.integers(0, S, n)
    sec2 = np.where(rng.random(n) < cfg.frac_secondary, (sec1 + rng.integers(1, S, n)) % S, -1)
    reg_day = -rng.integers(200, 3000, n)
    act_start = np.zeros(n, int)
    act_end = np.full(n, 10 ** 6)
    cancel_day = np.full(n, 10 ** 6)
    lam = np.clip(np.exp(rng.normal(np.log(cfg.activity_mu), 0.5, n)), 0.02, 0.5)
    role = np.zeros(n, int)

    perm = rng.permutation(n)
    n_new, n_ceased = int(cfg.frac_new_biz * n), int(cfg.frac_ceased * n)
    new_ids, ceased_ids, rest = perm[:n_new], perm[n_new:n_new + n_ceased], perm[n_new + n_ceased:]
    reg_day[new_ids] = rng.integers(10, days - 60, n_new)
    act_start[new_ids] = reg_day[new_ids]
    act_end[ceased_ids] = rng.integers(60, days - 30, n_ceased)
    cancel_day[ceased_ids] = act_end[ceased_ids]

    k_single, k_ring = int(cfg.frac_single * n), int(cfg.frac_ring * n)
    k_shell, k_hr = int(cfg.frac_shell * n), int(cfg.frac_hitrun * n)
    single_ids, ring_pool = rest[:k_single], rest[k_single:k_single + k_ring]
    shell_ids = rest[k_single + k_ring:k_single + k_ring + k_shell]
    hr_ids = rest[k_single + k_ring + k_shell:k_single + k_ring + k_shell + k_hr]
    role[single_ids], role[ring_pool], role[shell_ids], role[hr_ids] = SINGLE, RING, SHELL, HITRUN

    # rings of 3-5
    rings, i = [], 0
    while i + 3 <= len(ring_pool):
        k = int(rng.integers(3, 6))
        k = min(k, len(ring_pool) - i)
        if k < 3:
            break
        rings.append(list(ring_pool[i:i + k]))
        i += k
    for m in ring_pool[i:]:
        role[m] = NORMAL
    ring_of = np.full(n, -1)
    for rid, mem in enumerate(rings):
        ring_of[mem] = rid
        sec1[mem] = sec1[mem[0]]            # a ring passes ONE kind of goods around the loop

    # legitimate trading groups (decoys): stable, normal-labelled cyclic trade
    legit_pool = rest[k_single + k_ring + k_shell + k_hr:]
    legit_pool = legit_pool[rng.permutation(len(legit_pool))][:int(cfg.frac_legit_cycles * n)]
    legit_groups, i = [], 0
    while i + 3 <= len(legit_pool):
        k = min(int(rng.integers(3, 5)), len(legit_pool) - i)
        if k < 3:
            break
        legit_groups.append(list(legit_pool[i:i + k]))
        i += k
    legit_of = np.full(n, -1)
    for gid, mem in enumerate(legit_groups):
        legit_of[mem] = gid
        sec1[mem] = sec1[mem[0]]

    # single-scheme actors: 1 or 2 schemes, per-scheme difficulty
    q = rng.uniform(cfg.q_low, cfg.q_high, n)
    sch1, sch2 = np.full(n, -1), np.full(n, -1)
    dif1, dif2 = np.zeros(n, int), np.zeros(n, int)
    for j, c in enumerate(single_ids):
        sch1[c] = SINGLE_SCHEMES[j % len(SINGLE_SCHEMES)]
        if rng.random() < 0.25:
            others = [s for s in SINGLE_SCHEMES if s != sch1[c]]
            sch2[c] = others[int(rng.integers(0, len(others)))]
        dif1[c], dif2[c] = rng.choice(3, p=DIFF_P), rng.choice(3, p=DIFF_P)

    # shells (F1)
    shell_diff = rng.choice(3, size=n, p=DIFF_P)
    sh_start = rng.integers(10, days - 60, n)
    sh_len = rng.integers(60, 150, n)
    reg_day[shell_ids] = sh_start[shell_ids] - rng.integers(3, 30, k_shell)
    act_start[shell_ids] = sh_start[shell_ids]
    act_end[shell_ids] = np.minimum(sh_start[shell_ids] + sh_len[shell_ids], days)
    lam[shell_ids] = 0.25

    # hit-and-run actors
    hr_diff = rng.choice(3, size=n, p=DIFF_P)
    ramp, spike = rng.integers(60, 121, n), rng.integers(30, 61, n)
    t0 = np.zeros(n, int)
    for c in hr_ids:
        t0[c] = int(rng.integers(0, days - (ramp[c] + spike[c]) + 1))
    reg_day[hr_ids] = t0[hr_ids] - rng.integers(0, 10, k_hr)
    act_start[hr_ids] = t0[hr_ids]
    ramp_end = t0 + ramp
    act_end[hr_ids] = (ramp_end + spike)[hr_ids]

    # GSTINs + registry
    used = set()
    gstin = np.array([make_gstin(rng, s, used) for s in state], dtype=object)

    # network (Barabasi-Albert, random orientation, 25 % reciprocal) without shell nodes
    G = nx.barabasi_albert_graph(n, cfg.ba_m, seed=cfg.seed)
    e = np.array(G.edges())
    flip_e = rng.random(len(e)) < 0.5
    s_, d_ = np.where(flip_e, e[:, 0], e[:, 1]), np.where(flip_e, e[:, 1], e[:, 0])
    rev = rng.random(len(e)) < 0.25
    src, dst = np.concatenate([s_, d_[rev]]), np.concatenate([d_, s_[rev]])
    keep = (role[src] != SHELL) & (role[dst] != SHELL)
    src, dst = src[keep], dst[keep]
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    deg = np.bincount(src, minlength=n)
    offs = np.concatenate([[0], np.cumsum(deg)])
    stable_pool = np.where((reg_day <= 0) & (act_end >= 10 ** 6) & (role != SHELL))[0]

    # shell buyer targets
    shell_slot = np.full(n, -1)
    shell_slot[shell_ids] = np.arange(k_shell)
    shell_targets = rng.choice(stable_pool, size=(max(k_shell, 1), 8))

    # ---- baseline event generation (Poisson with month-end seasonality for everyone)
    print("[2/6] simulating daily activity ...")
    d = np.arange(days)
    active = (d[None, :] >= act_start[:, None]) & (d[None, :] < act_end[:, None])
    lam_mat = lam[:, None] * mmult[None, :] * active
    for c in hr_ids:                                      # spike-phase frequency boost
        lam_mat[c, ramp_end[c]:ramp_end[c] + spike[c]] *= HR_FREQ[hr_diff[c]]
    counts = rng.poisson(lam_mat)
    flat = np.repeat(np.arange(n * days), counts.ravel())
    sup, day = flat // days, flat % days
    o = np.lexsort((rng.random(len(sup)), day, sup))
    sup, day = sup[o], day[o]
    ne = len(sup)
    print(f"      {ne:,} base events")

    # ---- labels
    lab = np.zeros(ne, np.int8)
    diff = np.full(ne, -1, np.int8)
    is_single = role[sup] == SINGLE
    hit = is_single & (rng.random(ne) < q[sup])
    second = (rng.random(ne) < 0.5) & (sch2[sup] >= 0)
    lab[hit] = np.where(second, sch2[sup], sch1[sup])[hit]
    diff[hit] = np.where(second, dif2[sup], dif1[sup])[hit]
    m = role[sup] == SHELL
    lab[m], diff[m] = 1, shell_diff[sup][m]
    m = (role[sup] == HITRUN) & (day >= ramp_end[sup])
    lab[m], diff[m] = 10, hr_diff[sup][m]

    # ---- invoice inputs
    print("[3/6] building invoices ...")
    sec = np.where((sec2[sup] >= 0) & (rng.random(ne) < 0.5), sec2[sup], sec1[sup])
    hsn = draw_hsn(sec)
    price = rng.uniform(pmin[sec], pmax[sec])
    qty = rng.integers(10, 501, ne).astype(float)
    disc = np.where(rng.random(ne) < 0.03, rng.uniform(0.08, 0.20, ne), rng.uniform(0, 0.08, ne))
    dec = (lab == 0) & (rng.random(ne) < 0.08)                # legit round-price decoys
    price[dec] = np.maximum(100, np.round(price[dec] / 100) * 100)
    disc[dec & (rng.random(ne) < 0.5)] = 0.0                  # ... half of them without discount
    disc[(lab == 0) & (rng.random(ne) < 0.05)] = 0.0          # legit zero-discount invoices

    # buyers
    dg = deg[sup]
    bidx = offs[sup] + (rng.random(ne) * np.maximum(dg, 1)).astype(int)
    buyer = np.where(dg > 0, dst[np.minimum(bidx, len(dst) - 1)], rng.choice(stable_pool, ne))
    ms = role[sup] == SHELL
    buyer[ms] = shell_targets[shell_slot[sup[ms]], rng.integers(0, 8, ms.sum())]
    for _ in range(6):
        bad = ((reg_day[buyer] > day) | (act_end[buyer] <= day) | (role[buyer] == SHELL)
               | (buyer == sup)) & ~ms
        if not bad.any():
            break
        buyer[bad] = rng.choice(stable_pool, bad.sum())
    # legit contract repeats: same buyer/HSN/price as previous invoice of the same supplier
    prev_ok = np.r_[False, sup[1:] == sup[:-1]]
    prev_ok[1:] &= (lab[:-1] == 0)
    con = (lab == 0) & prev_ok & (rng.random(ne) < 0.03)
    ci = np.where(con)[0]
    buyer[ci], hsn[ci], price[ci] = buyer[ci - 1], hsn[ci - 1], price[ci - 1]

    # scheme modifications
    slab_shift = np.zeros(ne, int)
    flip = np.zeros(ne, bool)
    for cls, (lo_hi) in ((2, F2_MULT), (1, SHELL_MULT), (10, HR_MULT)):
        mk = lab == cls
        price[mk] *= rng.uniform(lo_hi[diff[mk], 0], lo_hi[diff[mk], 1])
    mk = lab == 1                                          # shells sell in bulk
    qty[mk] = rng.integers(50, 501, mk.sum())
    mk = lab == 4
    # each F4 actor misuses a small fixed pool (1-2) of foreign HSNs, not a fresh
    # one per invoice -- realistic (a misclassifying supplier reuses the same wrong
    # code) and avoids inflating that supplier's HSN diversity into a shortcut signal
    f4_sup = np.unique(sup[mk])
    f4_pool_sec = (sec1[f4_sup] + rng.integers(1, S, len(f4_sup))) % S
    pool_size = rng.integers(1, 3, len(f4_sup))
    f4_hsn_pool = {}
    for c, psec, k in zip(f4_sup, f4_pool_sec, pool_size):
        f4_hsn_pool[c] = draw_hsn(np.full(k, psec))
    idx = np.where(mk)[0]
    pick = np.array([rng.choice(f4_hsn_pool[sup[i]]) for i in idx])
    hsn[idx] = pick
    mk = lab == 7
    if mk.any():
        u = F7_UNIT[diff[mk]]
        price[mk] = np.maximum(u, np.round(price[mk] / u) * u)
        qty[mk] = np.array([rng.choice([10, 20, 50, 100, 200, 500] if x == 0 else [10, 20, 25, 50, 100, 200]) for x in diff[mk]])
        disc[mk] = 0.0
    mk = lab == 8
    disc[mk] = rng.uniform(F8_DISC[diff[mk], 0], F8_DISC[diff[mk], 1])
    mk = lab == 9
    base_slab = hsn_slab[hsn]
    for i in np.where(mk)[0]:
        if diff[i] == 0:
            flip[i] = True
        elif diff[i] == 1:
            slab_shift[i] = 2 if base_slab[i] <= 1 else -2
        else:
            slab_shift[i] = -1 if base_slab[i] == 3 else 1

    # buyer GSTIN (F6 overrides)
    bg = gstin[buyer].copy()
    canc_ids = np.where(cancel_day < 10 ** 6)[0]
    for i in np.where(lab == 6)[0]:
        t = diff[i]
        if t == 2:
            ok = canc_ids[cancel_day[canc_ids] < day[i]]
            if len(ok):
                bg[i] = gstin[rng.choice(ok)]
                buyer[i] = -1
                continue
            t = 1
        if t == 1:
            bg[i] = make_gstin(rng, rng.choice(STATES), used)
        else:
            g14 = gstin[buyer[i]][:14]
            bad_c = rng.choice([c for c in CHARS if c != gstin_check_char(g14)])
            bg[i] = g14 + bad_c
        buyer[i] = -1

    # tax
    bstate = np.array([g[:2] for g in bg])
    intra = state[sup] == bstate
    slab_idx = np.clip(hsn_slab[hsn] + slab_shift, 0, 3)
    disc_amt, taxable, cgst, sgst, igst, total = compute_money(qty, price, disc, slab_idx, intra, flip)

    # F5 duplicates: copy the previous invoice of the same supplier, new number, later date
    print("[4/6] duplicates, rings ...")
    day = day.copy()
    for i in np.where(lab == 5)[0]:
        if i == 0 or sup[i - 1] != sup[i]:
            lab[i], diff[i] = 0, -1
            continue
        p = i - 1
        lo, hi = F5_DELAY[diff[i]]
        a, b = min(day[p] + lo, days - 1), min(day[p] + hi, days - 1)
        wts = mmult[a:b + 1]
        day[i] = a + int(rng.choice(len(wts), p=wts / wts.sum()))     # seasonal-weighted delay
        bg[i], hsn[i], qty[i], price[i] = bg[p], hsn[p], qty[p], price[p]
        disc_amt[i], taxable[i], cgst[i], sgst[i], igst[i], total[i] = (
            disc_amt[p], taxable[p], cgst[p], sgst[p], igst[p], total[p])

    main = pd.DataFrame(dict(sup=sup, day=day, buyer_gstin=bg, hsn=hsn, qty=qty, price=np.round(price, 2),
                             disc=disc_amt, taxable=taxable, cgst=cgst, sgst=sgst, igst=igst,
                             total=total, lab=lab, diff=diff, ring=-1))

    # ---- explicit events: rings + shell inbound decoys
    w_start = month_end_weights(dates[:days - 15], cfg.month_end_mult)
    rows = []                       # (supplier, buyer, day, qty, price, label, diff, ring)
    for rid, mem in enumerate(rings):
        dfc = int(rng.choice(3, p=DIFF_P))
        k = len(mem)
        s0 = sec1[mem[0]]
        for _ in range(int(rng.integers(15, 46))):
            d0 = int(rng.choice(days - 15, p=w_start))
            price = rng.uniform(pmin[s0], pmax[s0])         # sector-consistent unit price
            qty0 = int(rng.integers(10, 501))                # same goods quantity around the loop
            for j, mj in enumerate(mem):
                if j > 0:
                    price *= 1 - rng.uniform(0, RING_DECAY[dfc])
                    hi = min(d0 + RING_GAP[dfc], days - 1)
                    wts = mmult[d0:hi + 1]
                    d0 = d0 + int(rng.choice(len(wts), p=wts / wts.sum()))
                if rng.random() < RING_DROP[dfc]:
                    continue                                 # this hop was not invoiced this round
                rows.append((mj, mem[(j + 1) % k], min(d0, days - 1), qty0, round(price, 2), 3, dfc, rid))
    for mem in legit_groups:                                 # legitimate cyclic trade, labelled Normal
        k = len(mem)
        s0 = sec1[mem[0]]
        price0 = rng.uniform(pmin[s0], pmax[s0])
        qty0 = int(rng.integers(10, 501))
        for _ in range(int(rng.integers(10, 41))):
            d0 = int(rng.choice(days - 100, p=month_end_weights(dates[:days - 100], cfg.month_end_mult)))
            for j, mj in enumerate(mem):
                if j > 0:
                    hi = min(d0 + 30, days - 1)
                    wts = mmult[d0 + 12:hi + 1] if d0 + 12 <= hi else mmult[d0:hi + 1]
                    d0 = (d0 + 12 if d0 + 12 <= hi else d0) + int(rng.choice(len(wts), p=wts / wts.sum()))
                if rng.random() < 0.08:
                    continue
                rows.append((mj, mem[(j + 1) % k], min(d0, days - 1), qty0,
                             round(price0 * rng.uniform(0.98, 1.02), 2), 0, -1, -1))
    for c in shell_ids:
        if shell_diff[c] == 2:      # hard shells look like they buy a bit
            for _ in range(int(rng.integers(2, 5))):
                rows.append((int(rng.choice(stable_pool)), c, int(rng.integers(act_start[c], act_end[c])),
                             int(rng.integers(10, 50)), 50.0, 0, -1, -1))
    ex = pd.DataFrame(rows, columns=["sup", "buyer", "day", "qty", "price", "lab", "diff", "ring"])
    exs = ex.sup.values
    esec = sec1[exs]
    ehsn = draw_hsn(esec)
    ebg = gstin[ex.buyer.values]
    eintra = state[exs] == np.array([g[:2] for g in ebg])
    eslab = hsn_slab[ehsn]
    edisc = rng.uniform(0, 0.03, len(ex))
    ed, et, ec, es, ei, etot = compute_money(ex.qty.values.astype(float), ex.price.values, edisc, eslab,
                                            eintra, np.zeros(len(ex), bool))
    extra = pd.DataFrame(dict(sup=exs, day=ex.day.values, buyer_gstin=ebg, hsn=ehsn, qty=ex.qty.values.astype(float),
                              price=ex.price.values, disc=ed, taxable=et, cgst=ec, sgst=es, igst=ei,
                              total=etot, lab=ex.lab.values.astype(np.int8), diff=ex["diff"].values.astype(np.int8),
                              ring=ex.ring.values))
    df = pd.concat([main, extra], ignore_index=True)

    # ---- assemble outputs
    print("[5/6] assembling files ...")
    df = df.sort_values(["day", "sup"], kind="stable").reset_index(drop=True)
    ids = rng.permutation(len(df)) + 10_000_000
    inv = np.array([f"INV-{x}" for x in ids])
    date_str = dates[df.day.values].strftime("%Y-%m-%d")
    hsn_arr = np.array(hsn_list)
    ledger = pd.DataFrame({
        "Invoice_Number": inv, "Invoice_Date": date_str,
        "Supplier_GSTIN": gstin[df.sup.values], "Buyer_GSTIN": df.buyer_gstin.values,
        "Business_Sector": np.array(SECTOR_NAMES)[sec1[df.sup.values]],
        "HSN_Code": hsn_arr[df.hsn.values],
        "Item_Desc": np.array([SECTORS[s]["desc"] for s in SECTOR_NAMES])[hsn_sector[df.hsn.values]],
        "Quantity": df.qty.astype(int).values, "Unit_Price": df.price.values,
        "Discount_Amt": df.disc.values, "Taxable_Value": df.taxable.values,
        "CGST": df.cgst.values, "SGST": df.sgst.values, "IGST": df.igst.values,
        "Total_Value": df.total.values})
    cls_name = np.array(CLASSES)[df.lab.values]
    labels = pd.DataFrame({"Invoice_Number": inv, "Step": df.day.values,
                           "Is_Fraud": (df.lab.values > 0).astype(int), "Fraud_Typology": cls_name})
    meta = pd.DataFrame({"Invoice_Number": inv, "Supplier_Idx": df.sup.values,
                         "Actor_Role": np.array(ROLES)[role[df.sup.values]], "Scheme": cls_name,
                         "Difficulty": np.where(df["diff"].values >= 0, np.array(DIFFS)[np.maximum(df["diff"].values, 0)], ""),
                         "Ring_Id": df.ring.values})
    registry = pd.DataFrame({
        "GSTIN": gstin, "State_Code": state, "Status": np.where(cancel_day < 10 ** 6, "Cancelled", "Active"),
        "Registration_Date": (pd.Timestamp(cfg.start_date) + pd.to_timedelta(reg_day, unit="D")).strftime("%Y-%m-%d"),
        "Cancellation_Date": np.where(cancel_day < 10 ** 6,
                                      (pd.Timestamp(cfg.start_date) + pd.to_timedelta(np.minimum(cancel_day, 10 ** 5), unit="D")).strftime("%Y-%m-%d"), "")})
    hsn_table = pd.DataFrame({"HSN_Code": hsn_list, "Sector": np.array(SECTOR_NAMES)[hsn_sector],
                              "GST_Rate_Pct": SLABS[hsn_slab]})

    # splits: supplier-disjoint (rings stay together) and temporal
    grp = np.where(ring_of >= 0, n + ring_of,
                   np.where(legit_of >= 0, n + len(rings) + legit_of, np.arange(n)))
    g_split = {}
    for g in np.unique(grp):
        g_split[g] = rng.choice(["train", "val", "test"], p=cfg.split_probs)
    sup_split = np.array([g_split[g] for g in grp])
    t_train, t_val = int(cfg.split_probs[0] * days), int((cfg.split_probs[0] + cfg.split_probs[1]) * days)
    tsplit = np.where(df.day.values < t_train, "train", np.where(df.day.values < t_val, "val", "test"))
    splits = pd.DataFrame({"Invoice_Number": inv, "split_supplier": sup_split[df.sup.values], "split_time": tsplit})
    return ledger, labels, registry, hsn_table, splits, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_v2")
    ap.add_argument("--n-companies", type=int, default=10000)
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    cfg = Config(n_companies=a.n_companies, days=a.days, seed=a.seed)
    ledger, labels, registry, hsn_table, splits, meta = build(cfg)
    os.makedirs(a.out, exist_ok=True)
    ledger.to_csv(f"{a.out}/raw_gst_ledger.csv", index=False)
    labels.to_csv(f"{a.out}/ground_truth_labels.csv", index=False)
    registry.to_csv(f"{a.out}/gstin_registry.csv", index=False)
    hsn_table.to_csv(f"{a.out}/hsn_rate_table.csv", index=False)
    splits.to_csv(f"{a.out}/splits.csv", index=False)
    meta.to_csv(f"{a.out}/invoice_metadata.csv", index=False)
    json.dump(asdict(cfg), open(f"{a.out}/config.json", "w"), indent=2)
    print(f"[6/6] done: {len(ledger):,} invoices -> {a.out}/")
    print(labels.Fraud_Typology.value_counts().to_string())


if __name__ == "__main__":
    main()
