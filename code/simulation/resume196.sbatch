#!/bin/bash
#SBATCH --job-name=ruby-r196
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100&icelake
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/r196_%j.out
# D = 196 two-site resume from beta = 100 to 300 (HZ passed via --export); stops and saves after 11.3 h
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation
JULIA_NUM_THREADS=8 /mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --project=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch resume196.jl $HZ 196 300.0 ${DT:-0.01} 11.3
