"""Pilot check: CV_0 and LH_0 for each code. Prints header, fields, units hints and the ten relations."""
import os
import sys
import h5py
import numpy as np
from camels_relations import CODES, RELATIONS, GROUP_FIELDS, SUB_FIELDS, read_catalog, measure

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
np.set_printoptions(precision=3, suppress=True, linewidth=160)

for code in CODES:
    for run in ["CV_0", "LH_0"]:
        path = os.path.join(RAW, code, run.split("_")[0], run, "groups_090.hdf5")
        print(f"\n===== {code} {run}  {os.path.getsize(path) / 1e6:.1f} MB")
        with h5py.File(path, "r") as f:
            h = dict(f["Header"].attrs)
            print("  header:", {k: (np.round(v, 5) if np.ndim(v) == 0 else v) for k, v in h.items()
                                if k in ("Redshift", "BoxSize", "HubbleParam", "Omega0", "OmegaLambda", "Time",
                                         "Ngroups_Total", "Nsubgroups_Total", "NumFiles")})
            print("  top-level groups:", list(f.keys()),
                  "| n Group fields", len(f["Group"]), "| n Subhalo fields", len(f["Subhalo"]))
            for g, names in (("Group", GROUP_FIELDS), ("Subhalo", SUB_FIELDS)):
                for k in names:
                    if k not in f[g]:
                        print(f"  MISSING {g}/{k}")
                        continue
                    d = f[g][k]
                    a = d[:]
                    fin = np.isfinite(a)
                    pos = a[fin & (a > 0)]
                    print(f"  {g}/{k:24s} {str(d.shape):12s} {d.dtype}  nonfinite={(~fin).sum()} "
                          f"frac>0={len(pos) / max(a.size, 1):.3f} "
                          f"median>0={np.median(pos) if len(pos) else np.nan:.4g} max={a[fin].max():.4g}"
                          f"  attrs={dict(d.attrs) if len(d.attrs) else ''}")
        c = read_catalog(path)
        # unit sanity for galaxies with Mstar in 1e10..3e10 Msun/h
        ms = c["SubhaloMassInRadType"][:, 4] * 1e10
        s = (ms > 1e10) & (ms < 3e10)
        print(f"  galaxies with 1e10<Mstar<3e10: n={s.sum()}  median Vmax={np.median(c['SubhaloVmax'][s]):.1f}  "
              f"R_half*={np.median(c['SubhaloHalfmassRadType'][s, 4]):.2f}  "
              f"SFR={np.median(c['SubhaloSFRinRad'][s]):.3f}  Z*={np.median(c['SubhaloStarMetallicity'][s]):.4f}  "
              f"Zgas={np.median(c['SubhaloGasMetallicity'][s]):.4f}  "
              f"MBH={np.median(c['SubhaloBHMass'][s]) * 1e10:.3g}")
        for key, (y, n) in measure(c).items():
            print(f"  {key:12s} {y}  n={n}")
sys.stdout.flush()
