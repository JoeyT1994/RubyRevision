# Detailed profile: BP sweeps per update and sub-steps of a bond-gate application. usage: julia profile_detail.jl <chi>
include("ruby_resume_lib.jl")
const TNQS_ = TensorNetworkQuantumSimulator
R = "/mnt/home/jtindall/ceph/Data/RubyLattice"
chi = parse(Int, ARGS[1]); T = Float32; hz = 2.25
t, s = load_state("$R/ThermalStatesFullDiagram/h$(hz)Chi$(chi)Beta200.0.jld2")
t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{T})(t_bpc); dtype = datatype(t_bpc)
t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
dτ = 0.002; Jt = Jd = Jh = 1.0; v1, v2 = (1,1), (3,1)
bg = [adapt(dtype)(f(s, Jt, Jh, Jd, 2*dτ)) for f in (se_nw_gate, sw_ne_gate, n_s_gate)]
kw = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)
sync_time(f) = (CUDA.synchronize(); t0 = time(); r = f(); CUDA.synchronize(); (r, time() - t0))

# --- bond gate sub-steps (mirrors simple_update_iTNS)
function timed_bond(o, ψ_bpc, v⃗)
    tm = Dict{String,Float64}()
    tk(n, f) = (CUDA.synchronize(); t0 = time(); r = f(); CUDA.synchronize(); tm[n] = get(tm, n, 0.0) + time() - t0; r)
    ψ = network(ψ_bpc)
    envs = TNQS_.incoming_messages(ψ_bpc, v⃗)
    ψ1, ψ2 = ψ[v⃗[1]], replaceind(ψ[v⃗[3]], commonind(ψ[v⃗[3]], ψ[v⃗[2]]), commonind(ψ[v⃗[2]], ψ[v⃗[1]]))
    e1 = filter(env -> hascommoninds(env, ψ1), envs); e2 = filter(env -> hascommoninds(env, ψ2), envs)
    s1 = tk("sqrt/inv-sqrt of envs", () -> pseudo_sqrt_inv_sqrt.(e1)); s2 = tk("sqrt/inv-sqrt of envs", () -> pseudo_sqrt_inv_sqrt.(e2))
    for m in first.(s1); ψ1 = tk("absorb sqrt envs", () -> ψ1 * m); end
    for m in first.(s2); ψ2 = tk("absorb sqrt envs", () -> ψ2 * m); end
    sv1 = commoninds(ψ1, o); sv2 = commoninds(ψ2, o)
    Q1, R1 = tk("QR", () -> qr(ψ1, uniqueinds(uniqueinds(ψ1, ψ2), sv1)))
    Q2, R2 = tk("QR", () -> qr(ψ2, uniqueinds(uniqueinds(ψ2, ψ1), sv2)))
    r1 = commoninds(Q1, R1)
    oR = tk("gate on R", () -> ITensors.apply(o, R1 * R2))
    sv = Ref(ITensor())
    R1n, R2n, spec = tk("SVD", () -> factorize_svd(oR, unioninds(r1, sv1); ortho = "none", singular_values! = sv, maxdim = chi, cutoff = 1e-12))
    for m in last.(s1); Q1 = tk("absorb inv-sqrt envs", () -> Q1 * dag(m)); end
    for m in last.(s2); Q2 = tk("absorb inv-sqrt envs", () -> Q2 * dag(m)); end
    a = tk("rebuild tensors Q*R", () -> Q1 * R1n); b = tk("rebuild tensors Q*R", () -> Q2 * R2n)
    return tm, ITensors.dims(ψ1), ITensors.dims(r1)
end
for rep in 1:3
    tm, sz, rd = timed_bond(bg[1], t_bpc, [v1, (2,1), v2])
    rep == 3 && (println("bond gate sub-steps (chi=$chi), tensor dims $sz, R index dims $rd:"); for (k, v) in sort(collect(tm), by = x -> -x[2]); println("  ", rpad(k, 24), round(v; digits=4), " s"); end)
end
