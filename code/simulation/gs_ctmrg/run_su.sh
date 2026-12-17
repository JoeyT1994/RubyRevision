#!/bin/bash
# Simple-update ground states, run locally in parallel (no Slurm). Each job: julia gs_su.jl h seed D
cd /mnt/home/jtindall/Documents/Ruby/code/simulation/gs_ctmrg
export JULIA_PKG_OFFLINE=true OPENBLAS_NUM_THREADS=2
LOG=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/gs_ctmrg/logs
JL=/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia
jobs=""
for D in 12 10 8 6 4; do
  for hs in "0.0 sym" "0.0 kekule" "0.0 stag" "2.25 sym" "2.25 c3"; do
    jobs+="$hs $D"$'\n'
  done
done
printf "%s" "$jobs" | xargs -P 12 -L 1 bash -c '$0 --startup-file=no --project=. -t 2 gs_su.jl $1 $2 $3 > '$LOG'/su_h$1_$2_D$3.log 2>&1' $JL
