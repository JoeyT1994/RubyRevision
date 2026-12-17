# Where does the Float32 GPU readout bias come from? Compare the double-layer of one site (with its two outer messages,
# ancillas traced) contracted in Float32 on the GPU, Float32 on the CPU and Float64, step by step.
using cuTENSOR
include(joinpath(@__DIR__, "..", "ruby_fast.jl")); include(joinpath(@__DIR__, "energy64.jl"))
using LinearAlgebra
t, s = load_state(ARGS[1])
b = adapt(CuArray{Float32})(BeliefPropagationCache(t))
b = TNQS_.update(b); rescale!(b)
for it in 1:20; global b, d = TNQS_._update(b; maxiter = 5, tolerance = 1e-9); rescale!(b); end
v, vm = (1,1), (2,1)
function half(up; order = :msgs_first)
    tt = adapt(up)(network(b)[v]); X = tt
    ms = [adapt(up)(message(b, NamedEdge(vb => v))) for vb in _BV if vb != vm]
    anc = s[v][4:6]; td = replaceinds(dag(prime(tt)), prime.(anc), anc)
    X1 = tt * ms[1]; X2 = X1 * ms[2]
    E = X2 * td
    return adapt(Vector{Float64})(X1), adapt(Vector{Float64})(X2), adapt(Vector{Float64})(E)
end
ref = half(CuArray{Float64})
rel(a, r) = norm(ITensors.array(a - r)) / norm(ITensors.array(r))
for (name, up) in (("GPU Float32", CuArray{Float32}), ("CPU Float32", Vector{Float32}))
    h = half(up)
    E, Er = h[3], ref[3]
    a = inds(Er)
    println(name, ": rel err  t*m1 = ", rel(h[1], ref[1]), "   t*m1*m2 = ", rel(h[2], ref[2]), "   double layer = ", rel(E, Er))
    A, Ar = ITensors.array(E, a...), ITensors.array(Er, a...)
    println("     sum(E)/sum(Eref) - 1 = ", sum(A) / sum(Ar) - 1, "   max|E|: ", maximum(abs, Ar), "  mean rel. signed err on largest 1% entries: ",
        (k = sortperm(vec(abs.(Ar)); rev = true)[1:max(1, length(Ar) ÷ 100)]; sum((vec(A)[k] .- vec(Ar)[k]) ./ vec(Ar)[k]) / length(k)))
end
