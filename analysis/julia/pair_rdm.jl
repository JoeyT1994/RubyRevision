# Spectrum of the two-triangle (six-spin) BP reduced density matrix across one link, with the total spin and S^z of
# the leading eigenstates. usage: julia pair_rdm.jl <state.jld2> ...
include("ruby_fast.jl")
using LinearAlgebra
for f in ARGS
    t, s = load_state(f)
    t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{Float32})(t_bpc)
    t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
    ρ = adapt(Vector{Float64})(thermal_rdm(t_bpc, s, [(1,1), (2,1), (3,1)]))
    sites = [s[(1,1)][1:3]; s[(3,1)][1:3]]
    C1, C2 = ITensors.combiner(sites...), ITensors.combiner(prime.(sites)...)
    M = Matrix(ITensors.array(ρ * C1 * C2)); M = (M + M') / 2; M ./= tr(M)
    opmat(o) = Matrix(ITensors.array(o * C1 * C2))
    idt(k) = ITensors.op("I", sites[k])
    full(name, k) = reduce(*, [j == k ? ITensors.op(name, sites[j]) : idt(j) for j in 1:6])
    Sz = sum(opmat(full("Sz", k)) for k in 1:6); Sx = sum(opmat(full("Sx", k)) for k in 1:6); iSy = sum(opmat(full("iSy", k)) for k in 1:6)
    S2 = Sz * Sz + Sx * Sx - iSy * iSy
    vals, vecs = eigen(Symmetric(M)); p = sortperm(vals; rev = true)
    println(basename(f)); println("  leading eigenvalues: ", round.(vals[p[1:12]]; digits = 4))
    for k in p[1:6]
        v = vecs[:, k]; println("    λ = $(round(vals[k]; digits = 4))  <S^2> = $(round(abs(v' * S2 * v); digits = 3))  |<S^z>| = $(round(abs(v' * Sz * v); digits = 3))")
    end
    flush(stdout)
end
