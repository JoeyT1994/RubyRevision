# Float64 reference for the β = 0 → 4, D = 64 validation (standard update, all Float64).
using cuTENSOR
include(joinpath(@__DIR__, "..", "ruby_fast.jl"))
v1, v2, vms = (1,1), (3,1), ((2,1), (2,2), (2,3)); Jt = Jd = Jh = 1.0; hz = 0.0; dτ = 0.01
g = unit_cell(3); vs = collect(vertices(g))
s = Dictionary(vs, [v ∉ vms ? [Index(2, "S=1/2") for _ in 1:6] : Index[] for v in vs])
ts = Dictionary(vs, [v ∉ vms ? ITensors.delta(s[v][1], s[v][4]) * ITensors.delta(s[v][2], s[v][5]) * ITensors.delta(s[v][3], s[v][6]) : ITensor(1.0) for v in vs])
t = TensorNetworkState(TensorNetwork(ts, g)); TNQS_.insert_virtualinds!(t; bond_dimension = 1)
t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{Float64})(t_bpc); dtype = datatype(t_bpc)
t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
V = Dict(v => adapt(dtype)(vertex_gate(s[v], Jt, hz, dτ)) for v in (v1, v2))
B = [adapt(dtype)(f(s, Jt, Jh, Jd, 2*dτ)) for f in (se_nw_gate, sw_ne_gate, n_s_gate)]
B3x2 = adapt(dtype)(n_s_gate(s, Jt, Jh, Jd, 4*dτ))
kw = (; maxdim = 64, cutoff = 1e-12, normalize_tensors = false)
es = Float64[]
for i in 1:100
    for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
    for (g, vm) in ((B[1], vms[1]), (B[2], vms[2]), (B3x2, vms[3]), (B[2], vms[2]), (B[1], vms[1]))
        global t_bpc = apply_gate_iTNS!(g, t_bpc, [v1, vm, v2], dtype; kw...)
    end
    for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
    global t_bpc = bp_update(t_bpc); rescale!(t_bpc)
    i % 10 == 0 && push!(es, real(first(energy(t_bpc, s, Jt, Jh, Jd, hz))))
end
println("ref64 beta 0->4, D=64: e = ", round.(es; digits=8))
