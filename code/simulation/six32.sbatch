#!/bin/bash
#SBATCH --job-name=ruby-six32
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100&icelake
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/six32_%j.out
# four pinning strengths at D = 32 sharing one GPU
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation
J=/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia; P=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch
DT=${DT:-0.01}
for EPS in 0.0 0.005 0.01 0.02; do
  JULIA_NUM_THREADS=4 $J --project=$P six_site_pinned.jl 32 $EPS 0.0 200.0 $DT scan > logs/six32_eps${EPS}_${SLURM_JOB_ID}.log 2>&1 &
done
wait
