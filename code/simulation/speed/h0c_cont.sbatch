#!/bin/bash
#SBATCH --job-name=h0c256cont
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100|h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/h0c_%x_%j.out
# h = 0, D = 256, step 0.005: continue the beta = 106 run to beta = 206 (heat capacity and entropy down to T = 0.005J).
# Loop weight every 0.8 in beta over 194-206. Resumes from the latest checkpoint in the folder.
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation/speed
O=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/h0_consistent/dt0.005
J=/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia
P=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch
export JULIA_NUM_THREADS=8 JULIA_LOAD_PATH="@:$PWD/cutensor_env:@stdlib" USE_CT=1 FAST=cq OUT=$O LC_SPEC="194:206:40" MEAS_EVERY=10 E32_EVERY=0 LW_SPARSE=100000 LW_EARLY=0
c=$(ls -t $O/ckpt_fast_h0.0Chi256Beta*_F32.jld2 | head -1)
b=$(basename "$c" | sed -E 's/.*Beta([0-9.]+)_F32.*/\1/; s/\.$//'); echo "resuming from $c at beta = $b"
$J --startup-file=no --project=$P fresh_fast.jl 0.0 256 206.0 0.005 23.0 "$c" "$b" 2>&1 | grep --line-buffered -v "^\s*@"
