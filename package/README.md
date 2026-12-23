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

## Loading

```python
from load_tasks import *
X, y = load_pretrain("shmr")                     # all TNG runs, for f*
t = load_task("SIMBA", "shmr", n=10, assignment=0)
yhat = predict(t, fstar, a, ell, ell_u)          # posterior mean at t["Xv"]
```

Every simulation gives one row per mass bin, so N simulations give up to 5N rows. NaN bins are dropped, so there can be fewer.

`load_pretrain(rel)` returns all 1000 TNG runs:

| output | shape | meaning |
|---|---|---|
| `X` | (rows, 7), rows <= 5000 | six scaled parameters (Omega_m, sigma_8, log2 of A_SN1, A_SN2, A_AGN1, A_AGN2), then mass u in [0, 1] across the relation's range |
| `y` | (rows,) | relation value divided by the cosmic variance of its bin, so the noise has unit variance |

`load_task(code, rel, n, assignment)` returns a dict for one task, with `n` training simulations (1 to 80) and 20 validation simulations. `assignment` (0 to 4) picks one of five random splits; different relations use disjoint simulations.

| key | shape | meaning |
|---|---|---|
| `X` | (rows, 7), rows <= 5n | training inputs, same columns as above |
| `y` | (rows,) | training targets, in units of cosmic variance |
| `Sigma` | (rows, rows) | noise correlation of `y`: block diagonal, one block per simulation, unit diagonal |
| `Xv` | (rows_v, 7), rows_v <= 100 | validation inputs |
| `yv` | (rows_v,) | validation targets |
| `code`, `relation`, `family` | str | task labels |

`predict(task, fstar, a, ell, ell_u)` returns the posterior mean at `Xv`, shape (rows_v,). `fstar` maps an (rows, 7) array to (rows,).

`RELATIONS`, `CODES` and `FAMILY` list the relation keys, the three task codes and the family of each relation.
