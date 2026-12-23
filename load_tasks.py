"""Load CAMELS tasks. Needs only numpy. Run `python load_tasks.py` as a check."""
import os
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PRETRAIN = "IllustrisTNG"
CODES = ["SIMBA", "Astrid", "Swift-EAGLE"]
FAMILY = dict(shmr="stars", smf="stars", sfr="stars", fgas_halo="gas", gas_to_star="gas", zstar="metals",
              zgas="metals", mbh="black_holes", rstar="structure", vmax="structure")
RELATIONS = list(FAMILY)
_cache = {}


def _npz(name):
    if name not in _cache:
        with np.load(os.path.join(DATA, name + ".npz")) as f:
            _cache[name] = {k: f[k] for k in f.files}
    return _cache[name]


def scale_theta(t):
    """Raw (Om, s8, A_SN1, A_SN2, A_AGN1, A_AGN2) -> inputs of order unity."""
    return np.c_[(t[:, 0] - 0.3) / 0.2, (t[:, 1] - 0.8) / 0.2, np.log2(t[:, 2:])]


def _points(code, rel, rows):
    d, m = _npz(code), _npz("meta")
    e = m[rel + "_edges"]
    u = (0.5 * (e[1:] + e[:-1]) - e[0]) / (e[-1] - e[0])
    th = scale_theta(d["LH_theta"][rows])
    X = np.c_[np.repeat(th, len(u), 0), np.tile(u, len(rows))]
    y = (d["LH_" + rel][rows] / m[rel + "_sigma"]).ravel()
    ok = np.isfinite(y)                                    # drop undefined bins
    S = np.kron(np.eye(len(rows)), m[rel + "_R"])[np.ix_(ok, ok)] if len(rows) <= 200 else None
    return X[ok], y[ok], S


def load_pretrain(rel):
    """All TNG runs for one relation: X (N,7), y (N,). Train f*_rel on these."""
    X, y, _ = _points(PRETRAIN, rel, np.arange(len(_npz(PRETRAIN)["LH_theta"])))
    return X, y


def load_task(code, rel, n, assignment=0):
    """One task. X columns: 6 scaled parameters, then mass u in [0,1]. y is in units of cosmic variance."""
    if not 1 <= n <= 80:
        raise ValueError("n must be 1..80")
    s = _npz("splits")[code][assignment, RELATIONS.index(rel)]
    X, y, S = _points(code, rel, s[:n])
    Xv, yv, _ = _points(code, rel, s[80:])
    return dict(X=X, y=y, Sigma=S, Xv=Xv, yv=yv, code=code, relation=rel, family=FAMILY[rel])


def kernel(A, B, a, ell, ell_u, tau=100.0):
    du = ((A[:, None, 6] - B[None, :, 6]) / ell_u) ** 2
    dt = (((A[:, None, :6] - B[None, :, :6]) / np.asarray(ell)) ** 2).sum(-1)
    return a**2 / (1 + dt + du) + tau**2 / (1 + du)


def predict(task, fstar, a, ell, ell_u):
    """Posterior mean at Xv (Eq. 6 of the write-up). fstar: function X -> prediction for this relation."""
    X, Xv = task["X"], task["Xv"]
    K = kernel(X, X, a, ell, ell_u) + task["Sigma"]
    return fstar(Xv) + kernel(Xv, X, a, ell, ell_u) @ np.linalg.solve(K, task["y"] - fstar(X))


if __name__ == "__main__":
    for r in RELATIONS:
        X, y = load_pretrain(r)
        A = np.c_[np.ones(len(X)), X, X**2]                # quadratic stand-in for the network
        w = np.linalg.lstsq(A, y, rcond=None)[0]
        f = lambda Z: np.c_[np.ones(len(Z)), Z, Z**2] @ w
        for c in CODES:
            t = load_task(c, r, n=10)
            e = np.mean((t["yv"] - predict(t, f, 3.0, np.full(6, 3.0), 1.0)) ** 2)
            print(f"{c:12s} {r:12s} X{t['X'].shape} Xv{t['Xv'].shape} validation loss {e:.2f}")
