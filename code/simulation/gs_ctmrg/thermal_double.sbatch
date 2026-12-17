#!/bin/bash
#SBATCH --job-name=ruby-ctmdbl
#SBATCH --partition=ccq
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --output=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/gs_ctmrg/thermal/logs/double_D16_b%x_%j.out
# BP vs iCTMRG energy on the double-layer network of the D = 16 h = 0 thermal state at beta = $BETA (chi = 32, 64, 96).
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation/gs_ctmrg
export THERMAL_CELL=4x2
T=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/gs_ctmrg/thermal
echo "[$(date)] job $SLURM_JOB_ID on $(hostname), beta = $BETA, chi = ${CHIS:-32,64,96}" > $T/logs/double_D16_b${BETA}_cluster.log
/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --startup-file=no --project=. -t 32 thermal_double.jl $T/h0.0Chi16Beta${BETA}.npz ${CHIS:-32,64,96} 40 >> $T/logs/double_D16_b${BETA}_cluster.log 2>&1
