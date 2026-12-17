#!/bin/bash
#SBATCH --job-name=ruby-bench
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100&icelake
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/bench_%j.out
set -euo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation
nvidia-smi --query-gpu=name,memory.total --format=csv
export JULIA_NUM_THREADS=16
/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --project=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch -e 'using Pkg; Pkg.precompile()'
/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --project=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch bench_driver.jl
