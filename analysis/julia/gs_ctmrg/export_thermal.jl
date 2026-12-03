# Export a saved two-site thermal state (purified ρ^{1/2}, Research-package JLD2) as raw arrays for TNQS-main.
# Run in the Research environment: julia --project=~/.julia/dev/TensorNetworkQuantumSimulatorResearch export_thermal.jl <in1.jld2> <out1.npz> [<in2> <out2> ...]
# The link vertices (2,k) are absorbed into B = (3,1). Output: A[s1..s6, l1, l2, l3], B[s1..s6, l1, l2, l3] (column-major,
# Float64), l_k the bond through (2,k): k = 1 se_nw, 2 sw_ne, 3 n_s (ruby_functions.jl).
using JLD2, NPZ, ITensors
using TensorNetworkQuantumSimulator
const TNQS = TensorNetworkQuantumSimulator
using NamedGraphs: NamedEdge
for (fin, fout) in Iterators.partition(ARGS, 2)
    isfile(fout) && continue
    println(basename(fin))
    d = JLD2.load(fin)
    t, s = d["density_matrix"], d["sinds"]
    A, B = t[(1, 1)], t[(3, 1)]
    la = [only(commoninds(A, t[(2, k)])) for k in 1:3]
    for k in 1:3
        m = t[(2, k)]
        B = B * m
    end
    lb = [only(commoninds(B, la[k])) for k in 1:3]   # B now carries A's leg on each bond
    @assert lb == la
    println("A dims ", dim.(inds(A)), "  site dims ", dim.(s[(1, 1)]), "  eltype ", eltype(ITensors.array(A)))
    maxim = max(maximum(abs, imag.(ITensors.array(A))), maximum(abs, imag.(ITensors.array(B))))
    println("max |imag| = $maxim")
    Aa = real(Array(ITensors.array(A, s[(1, 1)]..., la...)))
    Ba = real(Array(ITensors.array(B, s[(3, 1)]..., la...)))
    npzwrite(fout, Dict("A" => Aa, "B" => Ba))
    println("bond dims ", dim.(la))

    GC.gc()
end
