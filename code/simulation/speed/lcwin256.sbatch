#!/bin/bash
#SBATCH --job-name=ruby-lcwin256
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100|h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=0-06:00:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/lcwin256_%j.out
# D = 256 loop correction near T = 0.01: continue the saved beta = 100 state of field HZ (STATE, via --export) to
# beta = 112 with the lean loop weight (lw_lean.jl) every 0.8 in beta, for s_LC = s_BP + Δ − β dΔ/dβ at beta = 100.
# States without BP messages get the messages re-solved (BP0_BLOCKS); the energies are checked against the original run.
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation/speed
D=/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/lcwin256; mkdir -p $D
nvidia-smi --query-gpu=name,memory.total --format=csv
J=/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia
P=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch
export JULIA_NUM_THREADS=8 JULIA_LOAD_PATH="@:$PWD/cutensor_env:@stdlib" USE_CT=1 FAST=cq OUT=$D
export LC_WINDOWS="106" LC_HALFWIDTH=6.01 LW_EVERY=20 BP0_BLOCKS=60 CKPT_H=100
$J --startup-file=no --project=$P fresh_fast.jl $HZ 256 112.0 0.01 5.5 "$STATE" 100.0 2>&1 | grep -v "^\s*@"
