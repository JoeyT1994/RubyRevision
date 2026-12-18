#!/bin/bash
# Workstation runs in the one protocol (fast code, step 0.005, Float64 readout). Usage: local_queue.sh h0cont | h225
# h0cont: h = 0, D = 128 and 64 continued from beta = 106 to 206, and D = 16 from 0 to 206 (Fig. 1 main curves).
# h225:   h = 2.25, D = 64, 96, 128, 144 from 0 to 106 (Table S1).
cd /mnt/home/jtindall/Documents/Ruby/code/simulation/speed
L=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs
P=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch
export JULIA_NUM_THREADS=8 JULIA_LOAD_PATH="@:$PWD/cutensor_env:@stdlib" USE_CT=1 FAST=cq MEAS_EVERY=10 E32_EVERY=0 LW_SPARSE=100000 LW_EARLY=0
run() {  # h D beta_target LC_SPEC outdir
  local O=$5; mkdir -p $O; export OUT=$O LC_SPEC="$4"
  local c=$(ls -t $O/ckpt_fast_h$1Chi$2Beta*_F32.jld2 2>/dev/null | head -1)
  if [ -n "$c" ]; then
    local b=$(basename "$c" | sed -E 's/.*Beta([0-9.]+)_F32.*/\1/; s/\.$//'); [ "$b" = "$3" ] && return
    julia --startup-file=no --project=$P fresh_fast.jl $1 $2 $3 0.005 200 "$c" "$b" > $L/local_h$1_D$2_to$3.log 2>&1
  else
    julia --startup-file=no --project=$P fresh_fast.jl $1 $2 $3 0.005 200 > $L/local_h$1_D$2_to$3.log 2>&1
  fi
}
R=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission
case $1 in
  h0cont) for D in 128 64 16; do run 0.0 $D 206.0 "194:206:40" $R/h0_consistent/dt0.005; done ;;
  h225)   for D in 64 96 128 144; do run 2.25 $D 106.0 "94:106:100" $R/h2.25_consistent/dt0.005; done ;;
esac
