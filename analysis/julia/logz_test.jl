# Which part of the fast loop biases log Z? Compare Δln Z with -∫ e dβ over a short stretch.
# usage: julia logz_test.jl <statefile> <hz> <chi> <nsteps>
include("ruby_fast.jl")
statefile, hz, chi, nsteps = ARGS[1], parse(Float64, ARGS[2]), parse(Int, ARGS[3]), parse(Int, ARGS[4])
dτ = 0.01
function run_variant(T, fullbp; every = 1)
    t, s = load_state(statefile)
    t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{T})(t_bpc); dtype = datatype(t_bpc)
    t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
    v1, v2 = (1,1), (3,1); Jt = Jd = Jh = 1.0
    V = Dict(v => adapt(dtype)(vertex_gate(s[v], Jt, hz, dτ)) for v in (v1, v2))
    B = [adapt(dtype)(f(s, Jt, Jh, Jd, 2*dτ)) for f in (se_nw_gate, sw_ne_gate, n_s_gate)]
    B3x2 = adapt(dtype)(n_s_gate(s, Jt, Jh, Jd, 4*dτ))
    vms = ((2,1), (2,2), (2,3)); kw = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)
    es = Float64[real(first(energy(t_bpc, s, Jt, Jh, Jd, hz)))]; lz = 0.0
    for i in 1:nsteps
        for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
        t_bpc = apply_gate_iTNS!(B[1], t_bpc, [v1, vms[1], v2], dtype; kw...)
        t_bpc = apply_gate_iTNS!(B[2], t_bpc, [v1, vms[2], v2], dtype; kw...)
        t_bpc = apply_gate_iTNS!(B3x2, t_bpc, [v1, vms[3], v2], dtype; kw...)
        t_bpc = apply_gate_iTNS!(B[2], t_bpc, [v1, vms[2], v2], dtype; kw...)
        t_bpc = apply_gate_iTNS!(B[1], t_bpc, [v1, vms[1], v2], dtype; kw...)
        for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
        t_bpc = fullbp ? TNQS_.update(t_bpc) : bp_update(t_bpc)
        lz += log(partitionfunction(t_bpc)) / 6
        rescale!(t_bpc)
        i % every == 0 && push!(es, real(first(energy(t_bpc, s, Jt, Jh, Jd, hz))))
    end
    db = 4dτ * every
    integ = db * (sum(es) - (es[1] + es[end]) / 2)        # trapezoid ∫ e dβ
    println("T=$T fullbp=$fullbp: ΔlnZ = $lz, -∫e dβ = $(-integ), bias per unit β = $((lz + integ) / (4dτ*nsteps)), e: $(es[1]) -> $(es[end])"); flush(stdout)
end
for (T, full) in ((Float32, false), (Float32, true), (Float64, false), (Float64, true))
    run_variant(T, full; every = 5)
end
