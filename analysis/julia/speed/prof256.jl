# H100 profile at D = 256 from the latest h = 0 checkpoint: component times of the standard bond update, and the
# Float32 CholeskyQR3 alternative: its time and its accuracy against Householder QR on the actual site matrices.
using cuTENSOR
include(joinpath(@__DIR__, "..", "ruby_fast.jl"))
include(joinpath(@__DIR__, "cholqr.jl"))
println("cuTENSOR: ", Base.get_extension(ITensors.NDTensors, :NDTensorscuTENSORExt) !== nothing); flush(stdout)
t, s = load_state(ARGS[1]); chi = parse(Int, get(ARGS, 2, "256"))
v1, v2, vms = (1,1), (3,1), ((2,1), (2,2), (2,3)); Jt = Jd = Jh = 1.0; hz = 0.0; dτ = 0.01
t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{Float32})(t_bpc); dtype = datatype(t_bpc)
t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
B = [adapt(dtype)(f(s, Jt, Jh, Jd, 2*dτ)) for f in (se_nw_gate, sw_ne_gate, n_s_gate)]
kw = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)
tm(f) = (CUDA.synchronize(); t0 = time(); x = f(); CUDA.synchronize(); (x, time() - t0))
for rep in 1:3
    for (k, vm) in enumerate(vms)
        v⃗ = [v1, vm, v2]; o = B[k]; ψ = network(t_bpc)
        envs = TensorNetworkQuantumSimulator.incoming_messages(t_bpc, v⃗)
        ψ1, ψ2 = ψ[v⃗[1]], replaceind(ψ[v⃗[3]], commonind(ψ[v⃗[3]], ψ[v⃗[2]]), commonind(ψ[v⃗[2]], ψ[v⃗[1]]))
        e1 = filter(env -> hascommoninds(env, ψ1), envs)
        si, tsi = tm(() -> pseudo_sqrt_inv_sqrt.(e1))
        X, tabs = tm(() -> (x = ψ1; for m in first.(si); x = x * m; end; x))
        sv = commoninds(X, o); cind = commonind(ψ1, ψ2); c = [sv..., cind]
        (Q, R), tqr = tm(() -> qr(X, uniqueinds(X, c)))
        A, tqr2 = tm(() -> Q * R); Q = nothing
        _, tinv = tm(() -> (x = A; for m in last.(si); x = x * dag(m); end; x)); A = nothing; GC.gc(); CUDA.reclaim()
        (Qc, Rc), tcq = tm(() -> cholqr3(X, c))
        # accuracy: X ≈ Qc Rc, Qc orthonormal; R from both agrees up to signs ⇒ compare |R|ᵀ|R| = Gram reconstructions
        res = norm(Qc * Rc - X) / norm(X)
        rq = commonind(Qc, Rc); Qp = prime(Qc, rq); GC.gc(); CUDA.reclaim()
        orth = norm(dag(Qp) * Qc - adapt(dtype)(ITensors.denseblocks(ITensors.delta(rq, prime(rq))))) / sqrt(dim(rq))
        mn = "$(dim(uniqueinds(X, c)))×$(dim(c))"; Qc = Qp = X = nothing
        println("rep $rep bond $k  m×n = $mn:  sqrt/invsqrt $(round(tsi; digits=3))  absorb $(round(tabs; digits=3))  QR $(round(tqr; digits=3))  Q*R $(round(tqr2; digits=3))  absorb-inv $(round(tinv; digits=3))  |  cholQR3 $(round(tcq; digits=3)) s, ‖QR−X‖/‖X‖ = $(round(res; sigdigits=2)), ‖Q†Q−1‖ = $(round(orth; sigdigits=2))"); flush(stdout)
        GC.gc(); CUDA.reclaim()
    end
    (_, tg) = tm(() -> apply_gate_iTNS!(B[1], t_bpc, [v1, vms[1], v2], dtype; kw...))
    (_, tb) = tm(() -> (global t_bpc = bp_update(t_bpc); rescale!(t_bpc)))
    (_, te) = tm(() -> energy(t_bpc, s, Jt, Jh, Jd, hz))
    println("rep $rep: full bond gate $(round(tg; digits=2)) s, BP update $(round(tb; digits=2)) s, energy $(round(te; digits=2)) s"); flush(stdout)
end
