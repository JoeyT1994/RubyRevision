#!/bin/bash
#SBATCH --job-name=ruby-cont183
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/cont183_%j.out
# Continue the D = 128 h = 1.83 (m_z = 1/3 plateau) run from beta = 200 to 400 to see whether the entropy levels off.
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation
R=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission
JULIA_NUM_THREADS=4 /mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --project=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch \
  fresh.jl 1.83 128 400.0 0.01 7.5 $R/state_fresh_h1.83Chi128Beta200.0_F32.jld2 200.0
