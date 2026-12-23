"""Relations measured from one CAMELS SUBFIND catalog (groups_090.hdf5). Definitions follow CLAUDE.md section 3."""
import h5py
import numpy as np

CODES = ["IllustrisTNG", "SIMBA", "Astrid", "Swift-EAGLE"]
NBIN = 5
# key: (mass axis, log10 lo, log10 hi)
RELATIONS = dict(                 # ranges approved by Matt 2026-12-23 (were 11.0-12.75, 9.0-10.75, and 9.5-11.0 for mbh)
    shmr=("M200", 11.0, 12.0), smf=("Mstar", 8.5, 9.75), sfr=("Mstar", 8.5, 9.75),
    fgas_halo=("M200", 11.0, 12.0), gas_to_star=("Mstar", 8.5, 9.75), zstar=("Mstar", 8.5, 9.75),
    zgas=("Mstar", 8.5, 9.75), mbh=("Mstar", 9.25, 10.25), rstar=("Mstar", 8.5, 9.75),
    vmax=("Mstar", 8.5, 9.75))
GROUP_FIELDS = ["Group_M_Crit200", "GroupFirstSub", "GroupMassType", "GroupMass"]
SUB_FIELDS = ["SubhaloMassInRadType", "SubhaloMassType", "SubhaloSFRinRad", "SubhaloStarMetallicity",
              "SubhaloGasMetallicity", "SubhaloBHMass", "SubhaloHalfmassRadType", "SubhaloVmax"]
MIN_COUNT = 3


def edges(key):
    _, lo, hi = RELATIONS[key]
    return np.linspace(lo, hi, NBIN + 1)


def read_catalog(path):
    with h5py.File(path, "r") as f:
        out = dict(redshift=float(f["Header"].attrs["Redshift"]))
        for k in GROUP_FIELDS:
            out[k] = f["Group/" + k][:] if "Group" in f and k in f["Group"] else None
        for k in SUB_FIELDS:
            out[k] = f["Subhalo/" + k][:] if "Subhalo" in f and k in f["Subhalo"] else None
    return out


def _binned(logm, vals, key, stat):
    """Apply stat to vals in each mass bin; NaN where fewer than MIN_COUNT objects."""
    e = edges(key)
    idx = np.digitize(logm, e) - 1          # bins are [lo, hi)
    y, n = np.full(NBIN, np.nan), np.zeros(NBIN, int)
    for b in range(NBIN):
        v = vals[idx == b]
        n[b] = len(v)
        if n[b] >= MIN_COUNT:
            y[b] = stat(v)
    return y, n


def measure(c):
    """c: dict from read_catalog. Returns {key: (values (5,), counts (5,))}."""
    with np.errstate(divide="ignore", invalid="ignore"):
        m200 = c["Group_M_Crit200"].astype(float) * 1e10
        mstar = c["SubhaloMassInRadType"][:, 4].astype(float) * 1e10
        mgas = c["SubhaloMassInRadType"][:, 0].astype(float) * 1e10
        lm200, lms = np.log10(m200), np.log10(mstar)       # -inf for zero mass: falls outside all bins
        out = {}

        cen = c["GroupFirstSub"]
        ok = (cen >= 0) & (m200 > 0)
        ms_c = np.maximum(mstar[cen[ok]], 1e6)
        out["shmr"] = _binned(lm200[ok], np.log10(ms_c / m200[ok]), "shmr", np.median)

        e = edges("smf")
        n = np.histogram(lms[np.isfinite(lms)], e)[0]
        out["smf"] = (2 * np.sqrt(n + 3 / 8), n)

        out["sfr"] = _binned(lms, c["SubhaloSFRinRad"].astype(float), "sfr", lambda v: np.log10(v.mean() + 1e-4))

        gm = c["GroupMass"].astype(float)
        ok = gm > 0
        out["fgas_halo"] = _binned(lm200[ok], c["GroupMassType"][ok, 0] / gm[ok], "fgas_halo", np.median)

        ok = mstar > 0
        out["gas_to_star"] = _binned(lms[ok], np.log10(np.maximum(mgas[ok] / mstar[ok], 1e-3)), "gas_to_star",
                                     np.median)

        z = c["SubhaloStarMetallicity"].astype(float)
        ok = z > 0
        out["zstar"] = _binned(lms[ok], np.log10(z[ok]), "zstar", np.median)

        z = c["SubhaloGasMetallicity"].astype(float)
        ok = (z > 0) & (c["SubhaloMassType"][:, 0] > 0)
        out["zgas"] = _binned(lms[ok], np.log10(z[ok]), "zgas", np.median)

        bh = c["SubhaloBHMass"].astype(float) * 1e10
        ok = bh > 0
        out["mbh"] = _binned(lms[ok], np.log10(bh[ok]), "mbh", np.median)

        r = c["SubhaloHalfmassRadType"][:, 4].astype(float)
        ok = r > 0
        out["rstar"] = _binned(lms[ok], np.log10(r[ok]), "rstar", np.median)

        v = c["SubhaloVmax"].astype(float)
        ok = v > 0
        out["vmax"] = _binned(lms[ok], np.log10(v[ok]), "vmax", np.median)
    return out
