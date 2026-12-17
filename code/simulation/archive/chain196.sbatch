#!/bin/bash
#SBATCH --job-name=ruby-c196-h0
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/chain196_h0_%j.out
# D = 196, h = 0: continue cooling from the latest saved state to beta = 500 (Float32, second order, dtau = 0.01);
# saves energy and the loop correction (entropies by thermodynamic integration) and checkpoints after 11.5 h.
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation
D=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission
best=""; bbest=0
for f in $D/state_h0.0Chi196Beta*_F32_2ndorder.jld2 $D/state_fresh_h0.0Chi196Beta*_F32.jld2; do
  [ -e "$f" ] || continue
  b=$(basename "$f" | sed -E 's/.*Beta([0-9.]+)_F32.*/\1/; s/\.$//')
  if awk -v a="$b" -v c="$bbest" 'BEGIN{exit !(a>c)}'; then best="$f"; bbest="$b"; fi
done
echo "resuming from $best at beta = $bbest"
if awk -v a="$bbest" 'BEGIN{exit !(a>=499.9)}'; then echo "already at beta = 500"; exit 0; fi
nvidia-smi --query-gpu=name,memory.total --format=csv
JULIA_NUM_THREADS=8 /mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --project=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch fresh.jl 0.0 196 500.0 0.01 11.5 "$best" "$bbest"
