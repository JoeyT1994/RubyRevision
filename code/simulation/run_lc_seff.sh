#!/bin/bash
# Loop-corrected carrier-spin test: D = 64 Float32 with the hexagon correction measured every 5 steps, three neighbouring fields.
cd /mnt/home/jtindall/Documents/Ruby/code/simulation
J="/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --project=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch"
for h in 0.125 0.15 0.175; do EVERY5=1 PREC=32 $J fresh.jl $h 64 45.0 0.01 6.0 > logs/lcseff_D64_h$h.log 2>&1 & done
wait
