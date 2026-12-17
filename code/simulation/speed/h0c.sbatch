#!/bin/bash
#SBATCH --job-name=ruby-h0c
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100|h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/h0c_%x_%j.out
# Consistent h = 0 data for Fig. 1: fast code (Float32 CholeskyQR3, 2nd order), dtau = 0.005, Float64 readout, beta 0 -> 106
# (T = 0.01J plus the loop-correction window 94-106). usage: sbatch --time=... --export=ALL,DS="64 96 144",WALL=11 h0c.sbatch
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation/speed
O=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/h0_consistent/dt0.005; mkdir -p $O
nvidia-smi --query-gpu=name,memory.total --format=csv
J=/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia
P=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch
export JULIA_NUM_THREADS=8 JULIA_LOAD_PATH="@:$PWD/cutensor_env:@stdlib" USE_CT=1 FAST=cq OUT=$O LC_SPEC="94:106:100" MEAS_EVERY=10 E32_EVERY=0 LW_SPARSE=100000 LW_EARLY=0
for D in $DS; do
  c=$(ls -t $O/ckpt_fast_h0.0Chi${D}Beta*_F32.jld2 2>/dev/null | head -1)
  if [ -n "$c" ]; then
    b=$(basename "$c" | sed -E 's/.*Beta([0-9.]+)_F32.*/\1/; s/\.$//'); echo "D=$D: resuming from $c at beta = $b"
    [ "$b" = "106.0" ] && continue
    $J --startup-file=no --project=$P fresh_fast.jl 0.0 $D 106.0 0.005 ${WALL} "$c" "$b" 2>&1 | grep --line-buffered -v "^\s*@"
  else
    $J --startup-file=no --project=$P fresh_fast.jl 0.0 $D 106.0 0.005 ${WALL} 2>&1 | grep --line-buffered -v "^\s*@"
  fi
done
