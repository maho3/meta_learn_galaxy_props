"""Measure the ten relations in every catalog. One small npz per simulation in cache/; reruns skip finished ones.

Usage: python measure_all.py [nproc]
"""
import os
import sys
from multiprocessing import Pool
import numpy as np
from camels_relations import CODES, RELATIONS, read_catalog, measure

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW, CACHE = os.path.join(ROOT, "raw"), os.path.join(ROOT, "cache")
RUNS = [f"CV_{j}" for j in range(27)] + [f"LH_{j}" for j in range(1000)]


def one(job):
    code, run = job
    out = os.path.join(CACHE, code, run + ".npz")
    if os.path.exists(out):
        return None
    path = os.path.join(RAW, code, run.split("_")[0], run, "groups_090.hdf5")
    if not os.path.exists(path):
        return f"MISSING {code} {run}"
    try:
        c = read_catalog(path)
        res = measure(c)
    except Exception as e:                                   # unreadable file: report, do not cache
        return f"UNREADABLE {code} {run}: {type(e).__name__}: {e}"
    d = dict(redshift=c["redshift"])
    for k in RELATIONS:
        d[k], d[k + "_count"] = res[k]
    tmp = out + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, out)                                     # atomic, so a killed job leaves no partial file
    return None


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    for code in CODES:
        os.makedirs(os.path.join(CACHE, code), exist_ok=True)
    jobs = [(c, r) for c in CODES for r in RUNS]
    with Pool(nproc) as p:
        problems = [m for m in p.imap_unordered(one, jobs, chunksize=8) if m]
    done = sum(os.path.exists(os.path.join(CACHE, c, r + ".npz")) for c, r in jobs)
    print(f"cached {done} of {len(jobs)}")
    for m in sorted(problems):
        print(m)
