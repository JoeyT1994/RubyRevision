#!/bin/bash
# iCTMRG energies of saved states, run locally (no Slurm). usage: run_ctm.sh <h> <state tag> <χ list> [projector] [blas threads]
cd /mnt/home/jtindall/Documents/Ruby/analysis/julia/gs_ctmrg
export JULIA_PKG_OFFLINE=true OPENBLAS_NUM_THREADS=${5:-8}
OUT=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/gs_ctmrg
/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --startup-file=no --project=. -t 4 gs_ctm.jl $OUT/state_$2.jls $1 $3 ${4:-full} > $OUT/logs/ctm_$2_${4:-full}_chi$3.log 2>&1
