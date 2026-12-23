# CAMELS galaxy relations

Ten galaxy relations at z=0, measured in four CAMELS codes (L25n256): IllustrisTNG, SIMBA, Astrid, Swift-EAGLE. Each code has 1000 LH runs and 27 CV runs. Needs only numpy.

IllustrisTNG is the pre-training code, used for f*. The other three codes x 10 relations are the 30 tasks.

Run `python load_tasks.py` as a check. It should print 30 lines.

## Relations

Each relation is measured in 5 equal bins of log10 mass (Msun/h).

| key | family | mass axis, range | value |
|---|---|---|---|
| shmr | stars | M200, 11.0-12.0 | median log(Mstar_central / M200) |
| smf | stars | Mstar, 8.5-9.75 | 2 sqrt(N + 3/8), N = galaxies in bin |
| sfr | stars | Mstar, 8.5-9.75 | log(mean SFR + 1e-4) |
| fgas_halo | gas | M200, 11.0-12.0 | median Mgas / Mtot of the halo |
| gas_to_star | gas | Mstar, 8.5-9.75 | median log(Mgas / Mstar), floored at -3 |
| zstar | metals | Mstar, 8.5-9.75 | median log stellar metallicity |
| zgas | metals | Mstar, 8.5-9.75 | median log gas metallicity |
| mbh | black_holes | Mstar, 9.25-10.25 | median log MBH [Msun/h] |
| rstar | structure | Mstar, 8.5-9.75 | median log stellar half-mass radius [ckpc/h] |
| vmax | structure | Mstar, 8.5-9.75 | median log Vmax [km/s] |

A bin with fewer than 3 objects is NaN (except smf). This is under 4% of LH runs per bin, except mbh in Astrid, where it reaches 16% in the top bin.

## Files

`data/<code>.npz`

| array | shape | |
|---|---|---|
| `LH_id` | (1000,) | run index |
| `LH_theta` | (1000, 6) | Omega_m, sigma_8, A_SN1, A_SN2, A_AGN1, A_AGN2, raw values |
| `CV_id` | (27,) | run index |
| `LH_<key>`, `CV_<key>` | (1000, 5), (27, 5) | relation value per mass bin |
| `LH_<key>_count`, `CV_<key>_count` | (1000, 5), (27, 5) | objects per bin |

`data/meta.npz`

| array | shape | |
|---|---|---|
| `<key>_edges` | (6,) | log10 mass bin edges |
| `<key>_sigma` | (5,) | cosmic variance per bin, from the CV runs pooled over codes |
| `<key>_R` | (5, 5) | correlation between bins, off-diagonals shrunk by 0.9 |

`data/splits.npz`

| array | shape | |
|---|---|---|
| `SIMBA`, `Astrid`, `Swift-EAGLE` | (5, 10, 100) | row indices into the LH arrays: [assignment, relation, run]. Each assignment is a permutation of the 1000 runs, so relations use disjoint runs. |

## Loader

```python
from load_tasks import *
X, y = load_pretrain("shmr")                     # all TNG runs, for f*
t = load_task("SIMBA", "shmr", n=10, assignment=0)
yhat = predict(t, fstar, a, ell, ell_u)          # posterior mean at t["Xv"]
```

- `X` (rows, 7): six scaled parameters, then mass u in [0, 1]. One row per simulation and mass bin; NaN bins are dropped, so rows <= 5 x simulations.
- `y` (rows,): relation value divided by `sigma`, so the noise has unit variance.
- `load_task` returns `X, y, Sigma` from the first `n` runs of the split (n <= 80) and `Xv, yv` from the last 20. `Sigma` is the noise correlation of the training rows.
- `RELATIONS`, `CODES` and `FAMILY` list the keys, the task codes and the family of each relation.
