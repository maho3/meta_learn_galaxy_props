"""Diagnostic only: fine mass histograms per LH/CV run, to find bin ranges that keep NaN bins under 5%.

Writes cache/range_scan.npz. Usage: python range_scan.py [nproc]; then python range_scan.py report
"""
import os
import sys
from multiprocessing import Pool
import numpy as np
from camels_relations import CODES, read_catalog

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "cache", "range_scan.npz")
FINE = np.round(np.arange(8.0, 14.0001, 0.05), 2)
SEL = ["halo", "gal", "gal_zgas", "gal_bh"]       # which objects enter: shmr/fgas_halo; most Mstar relations; zgas; mbh
RUNS = [f"CV_{j}" for j in range(27)] + [f"LH_{j}" for j in range(1000)]


def one(job):
    code, run = job
    c = read_catalog(os.path.join(ROOT, "raw", code, run.split("_")[0], run, "groups_090.hdf5"))
    with np.errstate(divide="ignore"):
        lm200 = np.log10(c["Group_M_Crit200"].astype(float) * 1e10)
        lms = np.log10(c["SubhaloMassInRadType"][:, 4].astype(float) * 1e10)
    sel = dict(halo=lm200[c["GroupFirstSub"] >= 0], gal=lms,
               gal_zgas=lms[(c["SubhaloGasMetallicity"] > 0) & (c["SubhaloMassType"][:, 0] > 0)],
               gal_bh=lms[c["SubhaloBHMass"] > 0])
    return np.array([np.histogram(sel[s][np.isfinite(sel[s])], FINE)[0] for s in SEL])


def nan_frac(h, lo, hi):
    """h: (runs, nfine). Fraction of runs with fewer than 3 objects, for each of 5 equal bins in [lo, hi]."""
    e = np.linspace(lo, hi, 6)
    i = np.searchsorted(FINE, np.round(e, 2))
    return np.array([(h[:, i[b]:i[b + 1]].sum(1) < 3).mean() for b in range(5)])


if __name__ == "__main__":
    if sys.argv[1:] != ["report"]:
        nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
        with Pool(nproc) as p:
            res = {c: np.array(p.map(one, [(c, r) for r in RUNS], chunksize=8)) for c in CODES}
        np.savez(OUT, **res)
    d = np.load(OUT)
    np.set_printoptions(precision=1, suppress=True, linewidth=150)
    for si, s in enumerate(SEL):
        print(f"== {s}: worst-code NaN % per bin, LH runs (and number of CV runs with a NaN bin, all codes)")
        los = [11.0, 11.25] if s == "halo" else [8.5, 9.0, 9.25, 9.5]
        for lo in los:
            for w in [1.75, 1.5, 1.25, 1.0, 0.75]:        # total width; bins are w/5 dex
                f = np.array([nan_frac(d[c][27:, si], lo, lo + w) for c in CODES]) * 100
                ncv = sum(int((d[c][:27, si][:, np.searchsorted(FINE, round(lo, 2)):].sum(1) >= 0).sum() * 0)
                          for c in CODES)
                cvbad = sum(int(((np.array([d[c][:27, si][:, a:b].sum(1) for a, b in
                                            zip(np.searchsorted(FINE, np.round(np.linspace(lo, lo + w, 6), 2))[:-1],
                                                np.searchsorted(FINE, np.round(np.linspace(lo, lo + w, 6), 2))[1:])])
                                  < 3).any(0)).sum()) for c in CODES)
                print(f"  {lo:5.2f}-{lo + w:5.2f}  worst {f.max(0)}  max {f.max():5.1f}  by code "
                      f"{dict(zip(CODES, np.round(f.max(1), 1)))}  CV-NaN runs {cvbad + ncv}")
