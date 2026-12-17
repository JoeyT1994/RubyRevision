#!/bin/bash
#SBATCH --job-name=ruby-ed30
#SBATCH --partition=ccq
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/ed/ed30_%j.log
# 30-spin ED (5-cell cluster M = [2 -1; 1 2]) of the isotropic ruby Heisenberg model: 6 lowest S^z = 0, 2 lowest S^z = 1.
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation
/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --project=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch -t 64 ed_ruby.jl 2 -1 1 2 6 2
