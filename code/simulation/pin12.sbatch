#!/bin/bash
#SBATCH --job-name=ruby-pin12
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/pin12_D%x_%j.out
# m_z = 1/2 plateau (h = 2.25J) pinned C6 -> C3 test: four pin strengths on one GPU, D passed via --export=CHI=...
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation
J="/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --project=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch"
for eps in 0.0 0.005 0.01 0.02; do
  JULIA_NUM_THREADS=4 $J pin12.jl 2.25 $CHI $eps 200.0 0.01 11.5 > logs/pin12_D${CHI}_eps${eps}_${SLURM_JOB_ID}.log 2>&1 &
done
wait
