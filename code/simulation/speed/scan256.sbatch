#!/bin/bash
#SBATCH --job-name=ruby-scan256
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100|h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/scan256_%A_%a.out
# D = 256 field scan for the plateau figure, same protocol as the h = 0 series (step 0.005, Float64 readout): line SLURM_ARRAY_TASK_ID+1 of
# scan256_fields.txt gives "h beta_target" (plateau fields first). Loop weight every 1.0 in beta over 20-45 (carrier spin) and every
# 0.8 over 194-206 (entropy at T = 0.005, window centred on beta = 200), sparse every 40 otherwise. Resumes from its own checkpoint (BP messages kept).
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation/speed
read HZ BT < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" scan256_fields.txt)
D=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/scan256; mkdir -p $D
echo "h = $HZ, beta target = $BT"; nvidia-smi --query-gpu=name,memory.total --format=csv
J=/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia
P=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch
export JULIA_NUM_THREADS=8 JULIA_LOAD_PATH="@:$PWD/cutensor_env:@stdlib" USE_CT=1 FAST=cq OUT=$D LC_SPEC="20:45:50 194:206:40" MEAS_EVERY=10 E32_EVERY=0 LW_SPARSE=2000 LW_EARLY=0.5
c=$(ls -t $D/ckpt_fast_h${HZ}Chi256Beta*_F32.jld2 2>/dev/null | head -1)
if [ -n "$c" ]; then
  b=$(basename "$c" | sed -E 's/.*Beta([0-9.]+)_F32.*/\1/; s/\.$//'); echo "resuming from $c at beta = $b"
  $J --startup-file=no --project=$P fresh_fast.jl $HZ 256 $BT 0.005 46.5 "$c" "$b" 2>&1 | grep -v "^\s*@"
else
  $J --startup-file=no --project=$P fresh_fast.jl $HZ 256 $BT 0.005 46.5 2>&1 | grep -v "^\s*@"
fi
