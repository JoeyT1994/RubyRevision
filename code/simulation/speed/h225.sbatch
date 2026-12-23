#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100|h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/h225_%x_%j.out
# h = 2.25, bond dimension $D, step 0.005, beta 0 -> 106 with the loop weight every 2.0 over 94-106 (Table S1, T = 0.01J).
# Submit with: sbatch --job-name=h225_196 --time=14:00:00 --export=ALL,D=196,WALL=13 h225.sbatch
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation/speed
O=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/h2.25_consistent/dt0.005
J=/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia
P=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch
export JULIA_NUM_THREADS=8 JULIA_LOAD_PATH="@:$PWD/cutensor_env:@stdlib" USE_CT=1 FAST=cq OUT=$O LC_SPEC="94:106:100" MEAS_EVERY=10 E32_EVERY=0 LW_SPARSE=100000 LW_EARLY=0
c=$(ls -t $O/ckpt_fast_h2.25Chi${D}Beta*_F32.jld2 2>/dev/null | head -1)
if [ -n "$c" ]; then
  b=$(basename "$c" | sed -E 's/.*Beta([0-9.]+)_F32.*/\1/; s/\.$//'); echo "resuming from $c at beta = $b"
  $J --startup-file=no --project=$P fresh_fast.jl 2.25 $D 106.0 0.005 $WALL "$c" "$b" 2>&1 | grep --line-buffered -v "^\s*@"
else
  $J --startup-file=no --project=$P fresh_fast.jl 2.25 $D 106.0 0.005 $WALL 2>&1 | grep --line-buffered -v "^\s*@"
fi
