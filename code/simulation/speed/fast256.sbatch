#!/bin/bash
#SBATCH --job-name=ruby-f256
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100|h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/fast256_%j.out
# D = 256 cooling from beta = 0 at field HZ (via --export) with fresh_fast.jl; resumes from the latest checkpoint if any.
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation/speed
D=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission
nvidia-smi --query-gpu=name,memory.total --format=csv
J=/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia
P=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch
export JULIA_NUM_THREADS=8 JULIA_LOAD_PATH="@:$PWD/cutensor_env:@stdlib" USE_CT=1 FAST=cq
c=$(ls -t $D/ckpt_fast_h${HZ}Chi256Beta*_F32.jld2 2>/dev/null | head -1)
if [ -n "$c" ]; then
  b=$(basename "$c" | sed -E 's/.*Beta([0-9.]+)_F32.*/\1/; s/\.$//'); echo "resuming from $c at beta = $b"
  $J --startup-file=no --project=$P fresh_fast.jl $HZ 256 ${BT:-200.0} 0.01 46.5 "$c" "$b" 2>&1 | grep -v "^\s*@"
else
  $J --startup-file=no --project=$P fresh_fast.jl $HZ 256 ${BT:-200.0} 0.01 46.5 2>&1 | grep -v "^\s*@"
fi
