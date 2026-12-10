# Lean D = 256 profile (fits a 48 GB card): warm timings of the pieces of one bond update and of BP / energy.
using cuTENSOR
include(joinpath(@__DIR__, "..", "ruby_fast.jl"))
include(joinpath(@__DIR__, "cholqr.jl"))
t, s = load_state(ARGS[1]); chi = 256
v1, v2, vms = (1,1), (3,1), ((2,1), (2,2), (2,3)); Jt = Jd = Jh = 1.0; hz = 0.0; dτ = 0.01
t_bpc = BeliefPropagationCache(t); t = nothing; t_bpc = adapt(CuArray{Float32})(t_bpc); dtype = datatype(t_bpc)
t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
o = adapt(dtype)(se_nw_gate(s, Jt, Jh, Jd, 2*dτ))
tm(f) = (GC.gc(); CUDA.reclaim(); CUDA.synchronize(); t0 = time(); x = f(); CUDA.synchronize(); (x, time() - t0))
r(x) = round(x; digits = 3)
v⃗ = [v1, vms[1], v2]; ψ = network(t_bpc)
envs = TensorNetworkQuantumSimulator.incoming_messages(t_bpc, v⃗)
ψ1, ψ2 = ψ[v⃗[1]], replaceind(ψ[v⃗[3]], commonind(ψ[v⃗[3]], ψ[v⃗[2]]), commonind(ψ[v⃗[2]], ψ[v⃗[1]]))
e1 = filter(env -> hascommoninds(env, ψ1), envs); si = pseudo_sqrt_inv_sqrt.(e1)
X = ψ1; for m in first.(si); global X = X * m; end
sv = commoninds(X, o); c = [sv..., commonind(ψ1, ψ2)]; ψ1 = ψ2 = nothing
for rep in 1:3
    (QR_, tq) = tm(() -> qr(X, uniqueinds(X, c)))
    (_, tqr) = tm(() -> QR_[1] * QR_[2]); QR_ = nothing
    (_, tc) = tm(() -> cholqr3(X, c))
    (_, ts) = tm(() -> pseudo_sqrt_inv_sqrt.(e1))
    println("rep $rep: ITensors qr $(r(tq)) s, Q*R $(r(tqr)) s, cholQR3 $(r(tc)) s, env sqrt $(r(ts)) s"); flush(stdout)
end
X = nothing
for rep in 1:2
    (_, tb) = tm(() -> (global t_bpc = bp_update(t_bpc); rescale!(t_bpc)))
    (_, te) = tm(() -> energy(t_bpc, s, Jt, Jh, Jd, hz))
    (_, tg) = tm(() -> apply_gate_iTNS!(o, t_bpc, v⃗, dtype; maxdim = chi, cutoff = 1e-12, normalize_tensors = false))
    println("rep $rep: BP update $(r(tb)) s, energy $(r(te)) s, full std bond gate $(r(tg)) s"); flush(stdout)
end
