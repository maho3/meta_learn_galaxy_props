# CAMELS kernel transfer: how to run it

Read `camels_kernel_transfer_v2.pdf` for the method. You need Python, numpy, and whatever you use to train a small network. No raw simulation data is needed.

## What is in the package

- `data/`: ten galaxy relations measured in four simulation codes, plus noise levels and train/validation splits
- `load_tasks.py`: returns each task as arrays, and contains the kernel and the predictor
- `python load_tasks.py`: run this first. It should print 30 lines, one per task.

A **task** is one relation in one code: 3 codes (SIMBA, Astrid, Swift-EAGLE) x 10 relations = 30. The fourth code, IllustrisTNG, is only for pre-training.

```python
from load_tasks import *
X, y = load_pretrain("shmr")                    # TNG data for f*
t = load_task("SIMBA", "shmr", n=10)            # keys: X, y, Sigma, Xv, yv
yhat = predict(t, fstar, a, ell, ell_u)         # posterior mean at Xv
```

`X` has 7 columns: six scaled parameters, then mass in [0,1]. Each simulation gives up to 5 rows, one per mass bin. `y` is already divided by the cosmic variance, so noise has variance 1 and correlation `Sigma`.

## Step 1: train f*

For each relation, train a small network on `load_pretrain(relation)`: 7 inputs, 1 output, squared loss. A 2 x 64 MLP is a reasonable start. Choose the stopping point on held-out TNG *simulations*, not held-out rows. Then freeze it.

## Step 2: meta-learn the kernel

Learn 8 numbers, optimized as logs: `a`, `ell` (6 values), `ell_u`. Leave `tau` at its default.

Minimize the mean over training tasks of `mean((yv - predict(...))**2)`. Do this separately for each n. Try several starting points.

## Step 3: evaluate on held-out tasks

Hold out in two ways:
- **New relations:** one family at a time, in all codes (`FAMILY` in `load_tasks.py`)
- **New code:** one code at a time, all relations

Never use a held-out task's `yv` to choose anything. Compare, at n = 10, 20, 40, 80:

1. `f*` plus offset only (`a = 0`)
2. Default kernel (`a = 1`, all length scales 1)
3. Kernel tuned on each task's own `X, y`, by cross-validation over simulations
4. Meta-learned kernel

Repeat for `assignment` = 0 to 4 and average.

## Order of work

1. **Start small:** `shmr`, `fgas_halo`, `sfr`, `mbh` in all three codes, at n = 10 and 20. Report the fitted `a` for each task on its own, and the four methods above. **Send this to Matt before continuing.**
2. All ten relations and all n.
3. Loss against the number of training tasks T: use random subsets of the training tasks, one curve per n. Subtract the loss of the best kernel fitted directly to the test tasks.

## What to send back

- `results.csv`: `split, held_out, code, relation, n, T, assignment, method, loss`, one row per test task
- `kernels.csv`: the 8 learned values for each split, n, T and assignment
- The code
