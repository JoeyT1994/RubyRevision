#!/bin/bash
#SBATCH --job-name=ruby-f128-h1.83
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/fresh128_h1.83_%j.out
# D = 128 two-site run at h = 1.83J from beta = 0 to 200 (Float32, second order, dtau = 0.01); saves energy and the
# loop correction (entropies by thermodynamic integration); stops and checkpoints after 11.5 h
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation
nvidia-smi --query-gpu=name,memory.total --format=csv
JULIA_NUM_THREADS=8 /mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --project=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch fresh.jl 1.83 128 200.0 0.01 11.5
