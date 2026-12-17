#!/bin/bash
# simple-update ground states in the eight-triangle cell, near the 1/2 plateau and at h = 0
cd /mnt/home/jtindall/Documents/Ruby/code/simulation/gs_ctmrg
export JULIA_PKG_OFFLINE=true OPENBLAS_NUM_THREADS=1 RUBY_CELL=8
LOG=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/gs_ctmrg/logs
JL=/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia
printf "%s\n" "2.25 p4 8" "2.25 c3 8" "2.25 rnd 8" "2.25 sym 8" "2.25 p4 6" "2.25 rnd 6" "2.25 p4 10" "2.25 rnd 10" | \
  xargs -P 8 -L 1 bash -c '$0 --startup-file=no --project=. -t 1 gs_su.jl $1 $2 $3 > '$LOG'/su_h$1_$2_D$3_c8.log 2>&1' $JL
