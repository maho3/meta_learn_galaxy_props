"""Assemble package/ from cache/ and raw/params/, and run the hand-over checks of CLAUDE.md section 5.

Usage: python build_package.py
"""
import os
import shutil
import sys
import numpy as np
from camels_relations import CODES, RELATIONS, NBIN, edges

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE, PKG = os.path.join(ROOT, "cache"), os.path.join(ROOT, "package")
DATA, FIG = os.path.join(PKG, "data"), os.path.join(ROOT, "figures")
THETA = ["Omega_m", "sigma_8", "A_SN1", "A_SN2", "A_AGN1", "A_AGN2"]      # stored order
SPLIT_CODES = ["SIMBA", "Astrid", "Swift-EAGLE"]
NLH, NCV = 1000, 27
problems = []


def note(msg):
    problems.append(msg)
    print("  !! " + msg)


def read_params(code):
    """LH parameters keyed by run name, columns picked by header name."""
    path = os.path.join(ROOT, "raw", "params", code + "_LH.txt")
    with open(path) as f:
        header = f.readline().lstrip("#").split()
        rows = [ln.split() for ln in f if ln.strip() and not ln.startswith("#")]
    col = [header.index(k) for k in THETA]
    return {r[header.index("Name")]: [float(r[c]) for c in col] for r in rows}


def load_set(code, prefix, n):
    """Returns values (n,5) and counts (n,5) per relation, redshifts, and the list of runs without a cache file."""
    vals = {k: np.full((n, NBIN), np.nan) for k in RELATIONS}
    cnts = {k: np.full((n, NBIN), -1, dtype=np.int64) for k in RELATIONS}
    z, missing = np.full(n, np.nan), []
    for j in range(n):
        p = os.path.join(CACHE, code, f"{prefix}_{j}.npz")
        if not os.path.exists(p):
            missing.append(f"{prefix}_{j}")
            continue
        with np.load(p) as d:
            z[j] = d["redshift"]
            for k in RELATIONS:
                vals[k][j], cnts[k][j] = d[k], d[k + "_count"]
    return vals, cnts, z, missing


os.makedirs(DATA, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
cv, lh = {}, {}
any_missing = False
print("== per-code files")
for code in CODES:
    par = read_params(code)
    lv, lc, lz, lmiss = load_set(code, "LH", NLH)
    cvv, cvc, cz, cmiss = load_set(code, "CV", NCV)
    for m in lmiss + cmiss:
        note(f"{code} {m}: no measurement (missing or unreadable catalog)")
    any_missing |= bool(lmiss + cmiss)
    zall = np.r_[lz, cz]
    bad = np.where(np.isfinite(zall) & (np.abs(zall) >= 0.01))[0]
    if len(bad):
        note(f"{code}: {len(bad)} files with |z| >= 0.01")
    theta = np.array([par[f"LH_{j}"] for j in range(NLH)])
    out = dict(LH_id=np.arange(NLH), LH_theta=theta, CV_id=np.arange(NCV))
    for k in RELATIONS:
        out["LH_" + k], out["CV_" + k] = lv[k], cvv[k]
        out["LH_" + k + "_count"], out["CV_" + k + "_count"] = lc[k], cvc[k]
    np.savez(os.path.join(DATA, code + ".npz"), **out)
    cv[code], lh[code] = cvv, lv
    print(f"  {code:13s} LH {NLH - len(lmiss)}/{NLH}  CV {NCV - len(cmiss)}/{NCV}  max|z| {np.nanmax(np.abs(zall)):.2e}")

print("== check 2: TNG LH_0 theta")
with np.load(os.path.join(DATA, "IllustrisTNG.npz")) as d:
    t0 = d["LH_theta"][0]
want = [0.309, 0.979, 3.11234, 0.6685, 1.12194, 0.53182]
print("  ", t0, "OK" if np.allclose(t0, want) else "MISMATCH")
if not np.allclose(t0, want):
    note("TNG LH_0 theta does not match the expected values")

print("== meta.npz (sigma and R from pooled CV residuals)")
meta = {}
for k in RELATIONS:
    res = np.concatenate([cv[c][k] - cv[c][k].mean(0) for c in CODES])       # (108,5); NaN propagates on purpose
    nan_cv = {c: int(np.isnan(cv[c][k]).any(1).sum()) for c in CODES}
    if any(nan_cv.values()):
        note(f"{k}: CV runs with a NaN bin {nan_cv}; sigma/R are NaN for the affected bins")
    C = res.T @ res / (len(res) - len(CODES))
    sig = np.sqrt(np.diag(C))
    with np.errstate(invalid="ignore", divide="ignore"):
        R = C / np.outer(sig, sig)
    R = np.where(np.eye(NBIN, dtype=bool), R, 0.9 * R)
    meta[k + "_edges"], meta[k + "_sigma"], meta[k + "_R"] = edges(k), sig, R
    print(f"  {k:12s} sigma {np.round(sig, 4)}")
np.savez(os.path.join(DATA, "meta.npz"), **meta)

print("== splits.npz")
if any_missing:
    note("runs are missing: splits.npz NOT written")
else:
    rng = np.random.default_rng(0)                    # one generator; codes in SPLIT_CODES order, then assignment
    splits = {c: np.stack([rng.permutation(NLH).reshape(len(RELATIONS), 100) for _ in range(5)])
              for c in SPLIT_CODES}
    np.savez(os.path.join(DATA, "splits.npz"), **splits)
    print("  written", {c: s.shape for c, s in splits.items()})

print("== check 3: NaN fraction per bin in LH runs (percent); * marks > 5%")
flag = []
for k in RELATIONS:
    for c in CODES:
        f = 100 * np.isnan(lh[c][k]).mean(0)
        print(f"  {k:12s} {c:13s} " + " ".join(f"{x:5.1f}{'*' if x > 5 else ' '}" for x in f))
        flag += [(k, c, b, x) for b, x in enumerate(f) if x > 5]
if flag:
    note(f"{len(flag)} (relation, code, bin) cells exceed 5% NaN: "
         + ", ".join(sorted({f'{k} bin {b}' for k, _, b, _ in flag})))

print("== check 4: figures")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
STYLE = {"IllustrisTNG": ("#2a78d6", "o"), "SIMBA": ("#eb6834", "s"), "Astrid": ("#1baf7a", "^"),
         "Swift-EAGLE": ("#eda100", "D")}
for k, (axis, lo, hi) in RELATIONS.items():
    e = edges(k)
    x = 0.5 * (e[1:] + e[:-1])
    fig, ax = plt.subplots(figsize=(5.2, 3.8), dpi=130)
    for i, c in enumerate(CODES):
        col, mk = STYLE[c]
        with np.errstate(all="ignore"):
            med = np.nanmedian(cv[c][k], 0)
            p16, p84 = np.nanpercentile(cv[c][k], [16, 84], 0)
        dx = (i - 1.5) * 0.02
        ax.errorbar(x + dx, med, yerr=[med - p16, p84 - med], color=col, marker=mk, ms=6, lw=2, capsize=2, label=c)
    ax.set_xlabel(f"log10 {axis} [Msun/h]")
    ax.set_ylabel(k)
    ax.set_title(f"{k}: CV runs, median and 16-84% over 27 runs", fontsize=9, loc="left")
    ax.grid(alpha=0.25, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, k + ".png"))
    plt.close(fig)
print("  wrote", FIG)

for f in ("load_tasks.py", "README.md"):
    shutil.copy(os.path.join(ROOT, f), os.path.join(PKG, f))
print(f"== {len(problems)} things to report")
for p in problems:
    print("  - " + p)
sys.exit(0)
