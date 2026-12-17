#!/bin/bash
# second batch of simple-update ground states (symmetric seed redone with a random uniform triangle state; other fields)
cd /mnt/home/jtindall/Documents/Ruby/code/simulation/gs_ctmrg
export JULIA_PKG_OFFLINE=true OPENBLAS_NUM_THREADS=1
LOG=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/gs_ctmrg/logs
JL=/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia
printf "%s\n" "2.25 sym 12" "2.25 sym 10" "2.25 sym 8" "2.0 c3 8" "2.5 c3 8" "2.0 sym 8" "2.5 sym 8" "1.0 sym 8" "3.0 sym 8" "1.0 c3 8" "3.0 c3 8" | \
  xargs -P 6 -L 1 bash -c '$0 --startup-file=no --project=. -t 1 gs_su.jl $1 $2 $3 > '$LOG'/su_h$1_$2_D$3.log 2>&1' $JL
