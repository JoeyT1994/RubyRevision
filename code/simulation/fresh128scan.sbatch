#!/bin/bash
#SBATCH --job-name=ruby-f128scan
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/f128scan_%j.out
# D = 128 two-site runs (BP + loop correction, Float32, second order, dtau = 0.01) at several fields on one GPU.
# Passed via --export=HS="h1 h2 ...",BT=<beta_target>; each run checkpoints and stops after 11.5 h.
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation
J="/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --project=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch"
for h in $HS; do
  JULIA_NUM_THREADS=4 $J fresh.jl $h 128 $BT 0.01 11.5 > logs/f128scan_h${h}_b${BT}_${SLURM_JOB_ID}.log 2>&1 &
done
wait
