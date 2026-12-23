#!/bin/bash
#SBATCH --job-name=camels_rel
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16
#SBATCH --time=2:00:00
#SBATCH --partition=shared --account=phy240043
#SBATCH --output=/home/x-mho1/git/meta_learn_galaxy_props/logs/measure_%j.out
#SBATCH --error=/home/x-mho1/git/meta_learn_galaxy_props/logs/measure_%j.out
cd /home/x-mho1/git/meta_learn_galaxy_props
/home/x-mho1/.conda/envs/camels-rel/bin/python measure_all.py ${SLURM_CPUS_PER_TASK}
