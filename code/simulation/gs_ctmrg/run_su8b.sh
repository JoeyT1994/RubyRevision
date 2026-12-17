#!/bin/bash
# eight-triangle cell at h = 2.0, 2.5 (D = 8, random pinning seed), then iCTMRG χ = 32
cd /mnt/home/jtindall/Documents/Ruby/code/simulation/gs_ctmrg
export JULIA_PKG_OFFLINE=true OPENBLAS_NUM_THREADS=1 RUBY_CELL=8
LOG=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/gs_ctmrg/logs
JL=/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia
for h in 2.0 2.5; do
  ( $JL --startup-file=no --project=. -t 1 gs_su.jl $h rnd 8 > $LOG/su_h${h}_rnd_D8_c8.log 2>&1 && ./run_ctm.sh $h h${h}_rnd_D8_c8 32 half 4 ) &
done
wait
