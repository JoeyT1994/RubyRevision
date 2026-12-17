#!/bin/bash
# D = 64 Float32 runs for the carrier-spin test (two fields at a time, alongside the D = 128 runs)
cd /mnt/home/jtindall/Documents/Ruby/code/simulation
J="/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --project=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch"
for h in 0.125 0.175; do NOLC=1 PREC=32 $J fresh.jl $h 64 50.0 0.01 6.0 > logs/seff_D64_h$h.log 2>&1 & done
wait
for h in 0.225 0.275; do NOLC=1 PREC=32 $J fresh.jl $h 64 50.0 0.01 6.0 > logs/seff_D64_h$h.log 2>&1 & done
wait
