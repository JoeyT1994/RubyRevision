# Profile one second-order step at large D from a saved state. usage: julia profile196.jl <state.jld2> <chi>
include(joinpath(@__DIR__, "..", "ruby_fast.jl"))
include(joinpath(@__DIR__, "..", "loop_obs.jl"))
statefile, chi = ARGS[1], parse(Int, ARGS[2]); T = Float32; hz = 0.0; dτ = 0.01
t, s = load_state(statefile)
t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{T})(t_bpc); dtype = datatype(t_bpc)
t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
Jt = Jd = Jh = 1.0; v1, v2, vms = (1,1), (3,1), ((2,1), (2,2), (2,3))
B = [adapt(dtype)(f(s, Jt, Jh, Jd, 2*dτ)) for f in (se_nw_gate, sw_ne_gate, n_s_gate)]
V = adapt(dtype)(vertex_gate(s[v1], Jt, hz, dτ))
kw = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)
tm = Dict{String,Float64}()
tk(n, f) = (CUDA.synchronize(); t0 = time(); r = f(); CUDA.synchronize(); tm[n] = get(tm, n, 0.0) + time() - t0; r)
function timed_bond(o, ψ_bpc, v⃗)
    ψ = network(ψ_bpc)
    envs = TNQS_.incoming_messages(ψ_bpc, v⃗)
    ψ1, ψ2 = ψ[v⃗[1]], replaceind(ψ[v⃗[3]], commonind(ψ[v⃗[3]], ψ[v⃗[2]]), commonind(ψ[v⃗[2]], ψ[v⃗[1]]))
    e1 = filter(env -> hascommoninds(env, ψ1), envs); e2 = filter(env -> hascommoninds(env, ψ2), envs)
    s1 = tk("env sqrt/invsqrt", () -> pseudo_sqrt_inv_sqrt.(e1)); s2 = tk("env sqrt/invsqrt", () -> pseudo_sqrt_inv_sqrt.(e2))
    for m in first.(s1); ψ1 = tk("absorb sqrt envs", () -> ψ1 * m); end
    for m in first.(s2); ψ2 = tk("absorb sqrt envs", () -> ψ2 * m); end
    sv1 = commoninds(ψ1, o); sv2 = commoninds(ψ2, o)
    Q1, R1 = tk("QR", () -> qr(ψ1, uniqueinds(uniqueinds(ψ1, ψ2), sv1)))
    Q2, R2 = tk("QR", () -> qr(ψ2, uniqueinds(uniqueinds(ψ2, ψ1), sv2)))
    r1 = commoninds(Q1, R1)
    oR = tk("gate on R", () -> ITensors.apply(o, R1 * R2))
    sv = Ref(ITensor())
    R1n, R2n, spec = tk("SVD", () -> factorize_svd(oR, unioninds(r1, sv1); ortho = "none", singular_values! = sv, maxdim = chi, cutoff = 1e-12))
    for m in last.(s1); Q1 = tk("absorb invsqrt envs", () -> Q1 * dag(m)); end
    for m in last.(s2); Q2 = tk("absorb invsqrt envs", () -> Q2 * dag(m)); end
    a = tk("Q*R", () -> Q1 * R1n); b = tk("Q*R", () -> Q2 * R2n)
    return ITensors.dims(ψ1), ITensors.dims(oR)
end
println("site tensor dims: ", ITensors.dims(network(t_bpc)[v1])); flush(stdout)
for rep in 1:3
    empty!(tm)
    d1, d2 = timed_bond(B[1], t_bpc, [v1, vms[1], v2])
    tk("vertex gate", () -> apply_gate_iTNS!(V, t_bpc, [v1], dtype; kw...))
    tk("full bond gate (apply_gate_iTNS!)", () -> apply_gate_iTNS!(B[2], t_bpc, [v1, vms[2], v2], dtype; kw...))
    r = tk("bp_update (maxiter 5)", () -> TNQS_._update(t_bpc; maxiter = 5, tolerance = 1e-6))
    global t_bpc = first(r)
    tk("energy", () -> energy(t_bpc, s, Jt, Jh, Jd, hz))
    tk("loop_weight", () -> loop_weight(t_bpc, s))
    if rep >= 2
        println("rep $rep  psi1 dims $d1, oR dims $d2, BP iters = $(r[4]), diffs = $(r[2])")
        for (k, v) in sort(collect(tm), by = x -> -x[2]); println("  ", rpad(k, 36), round(v; digits = 4), " s"); end
        flush(stdout)
    end
end
println("GPU mem used: ", CUDA.memory_status())
