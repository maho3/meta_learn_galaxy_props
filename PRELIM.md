# Preliminary look at the relations

The ten relations at z=0, measured in the 27 CV runs of each code. The CV runs share the fiducial parameters and differ only in initial conditions, so the points are the median over runs in each mass bin and the error bars (16-84%) are cosmic variance. That scatter is the noise level `y` is divided by in the package. Masses are in Msun/h, logs are log10.

A task is one relation in one code, i.e. one coloured curve here plus how it moves with the six parameters. TNG (blue) is the pre-training code, so what the kernel has to model for the other three codes is their departure from the blue curve. These plots only show that departure at the fiducial point. The parameter dependence is in the LH runs; the last section shows it for one relation.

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

## Dependence on the parameters

The stellar-to-halo mass ratio in TNG, from its 1000 LH runs. Each panel splits the runs into five equal-count bins of one parameter (light to dark is low to high) and plots the median curve in each. The other five parameters vary freely within a bin.

![shmr vs theta in TNG](figures/shmr_vs_theta_IllustrisTNG.png)

A_SN1 has the largest effect, lowering the ratio by more than a dex across its range at all masses. Omega_m also lowers it, most of all in the lowest bin. A_SN2 changes the slope and not just the level: the curves cross near 10^11.3. sigma_8 has a small effect and the two AGN parameters almost none at these halo masses.

## Notes

The codes disagree by far more than the error bars in nearly every relation, so the same relation in two codes really is two different tasks. How much they disagree depends on the relation: halo gas fraction and black hole mass differ a lot, the stellar mass function much less.

Some departures from TNG look like a constant offset in mass (vmax in SIMBA), which the mass-only term of the kernel can absorb. Others change shape with mass (fgas_halo and rstar in SIMBA).
