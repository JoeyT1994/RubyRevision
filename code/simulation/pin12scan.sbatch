#!/bin/bash
#SBATCH --job-name=ruby-pinscan
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --output=/mnt/home/jtindall/Documents/Ruby/code/simulation/logs/pinscan_%j.out
# Field scan of the pinned C6 -> C3 susceptibility chi_O (O = m_A - m_B), D = 64, to beta = 200.
# Four fields per GPU, passed via --export=HS="h1 h2 h3 h4",EPS=0.005
set -uo pipefail
cd /mnt/home/jtindall/Documents/Ruby/code/simulation
J="/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --project=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch"
for h in $HS; do
  JULIA_NUM_THREADS=4 $J pin12.jl $h 64 $EPS 200.0 0.01 7.5 > logs/pinscan_h${h}_eps${EPS}_${SLURM_JOB_ID}.log 2>&1 &
done
wait
