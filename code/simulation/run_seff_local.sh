#!/bin/bash
# Local (workstation GPU) runs for the carrier-spin test: m_z(beta) at neighbouring fields in the m_z = 0 plateau (no loop correction).
cd /mnt/home/jtindall/Documents/Ruby/code/simulation
J="/mnt/home/jtindall/.julia/juliaup/julia-1.12.7+0.x64.linux.gnu/bin/julia --project=/mnt/home/jtindall/.julia/dev/TensorNetworkQuantumSimulatorResearch"
for h in 0.125 0.175 0.225 0.275; do NOLC=1 PREC=32 $J fresh.jl $h 64 50.0 0.01 6.0 > logs/seff_D64_h$h.log 2>&1 & done
wait
for h in 0.125 0.175; do NOLC=1 PREC=32 $J fresh.jl $h 128 50.0 0.01 8.0 > logs/seff_D128_h$h.log 2>&1 & done
wait
