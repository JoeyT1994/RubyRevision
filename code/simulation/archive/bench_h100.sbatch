#!/bin/bash
#SBATCH --job-name=ruby-bench256
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/bench256_%j.out
cd /mnt/home/jtindall/Documents/Ruby/code/simulation/speed
nvidia-smi --query-gpu=name,memory.total --format=csv
J=/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia
P=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch
export JULIA_NUM_THREADS=8 JULIA_LOAD_PATH="@:$PWD/cutensor_env:@stdlib"
USE_CT=0 $J --startup-file=no --project=$P bench_h100.jl 2>&1 | grep -v "^\s*@"
USE_CT=1 $J --startup-file=no --project=$P bench_h100.jl 2>&1 | grep -v "^\s*@"
