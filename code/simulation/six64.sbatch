#!/bin/bash
#SBATCH --job-name=ruby-six64
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100&icelake
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/six64_%j.out
# one pinning strength at D = 64 (EPS passed via --export)
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation
J=/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia; P=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch
JULIA_NUM_THREADS=8 $J --project=$P six_site_pinned.jl 64 $EPS 0.0 200.0 ${DT:-0.01} scan
