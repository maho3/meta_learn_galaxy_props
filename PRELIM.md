# Preliminary look at the relations

The ten relations at z=0, measured in the 27 CV runs of each code. The CV runs share the fiducial parameters and differ only in initial conditions, so the points are the median over runs in each mass bin and the error bars (16-84%) are cosmic variance. That scatter is the noise level `y` is divided by in the package. Masses are in Msun/h, logs are log10.

A task is one relation in one code, i.e. one coloured curve here plus how it moves with the six parameters. TNG (blue) is the pre-training code, so what the kernel has to model for the other three codes is their departure from the blue curve. These plots only show that departure at the fiducial point. The parameter dependence is in the LH runs and isn't plotted yet.

## Stars

Stellar-to-halo mass ratio, log(Mstar of the central / M200):

![shmr](figures/shmr.png)

Stellar mass function, stored as 2 sqrt(N + 3/8) with N the number of galaxies in the bin:

![smf](figures/smf.png)

Log of the mean star formation rate:

![sfr](figures/sfr.png)

## Gas

Halo gas fraction, median Mgas / Mtot of the halo:

![fgas_halo](figures/fgas_halo.png)

Galaxy gas-to-stellar mass ratio, median log:

![gas_to_star](figures/gas_to_star.png)

## Metals

Stellar metallicity, median log mass fraction:

![zstar](figures/zstar.png)

Gas metallicity, median log mass fraction:

![zgas](figures/zgas.png)

## Black holes

Median log black hole mass:

![mbh](figures/mbh.png)

## Structure

Stellar half-mass radius, median log in ckpc/h:

![rstar](figures/rstar.png)

Maximum circular velocity, median log in km/s:

![vmax](figures/vmax.png)

## Notes

The codes disagree by far more than the error bars in nearly every relation, so the same relation in two codes really is two different tasks. How much they disagree depends on the relation: halo gas fraction and black hole mass differ a lot, the stellar mass function much less.

Some departures from TNG look like a constant offset in mass (vmax in SIMBA), which the mass-only term of the kernel can absorb. Others change shape with mass (fgas_halo and rstar in SIMBA).
