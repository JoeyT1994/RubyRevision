# Pinned test of C6 -> C3 ordering in the m_z = 1/2 plateau (Ref. [7]: up triangles more polarized than down triangles).
# Two-site cell, Float32, second-order step (as fresh.jl); field h + eps on the up triangle (1,1), h - eps on the down triangle (3,1).
# Saves beta, energy (with the uniform field h), and the triangle magnetizations; O = m_A - m_B with m = -<Z> per spin.
# usage: julia pin12.jl <hz> <chi> <eps> <beta_target> <dtau> <wall_hours>
include("ruby_fast.jl")
const OUT = "/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/pin12"
mkpath(OUT)
hz, chi, ϵ, beta_target, dτ, wall = parse(Float64, ARGS[1]), parse(Int, ARGS[2]), parse(Float64, ARGS[3]), parse(Float64, ARGS[4]), parse(Float64, ARGS[5]), parse(Float64, ARGS[6])
v1, v2, vms = (1,1), (3,1), ((2,1), (2,2), (2,3))
g = unit_cell(3); vs = collect(vertices(g))
s = Dictionary(vs, [v ∉ vms ? [Index(2, "S=1/2") for _ in 1:6] : Index[] for v in vs])
ts = Dictionary(vs, [v ∉ vms ? ITensors.delta(s[v][1], s[v][4]) * ITensors.delta(s[v][2], s[v][5]) * ITensors.delta(s[v][3], s[v][6]) : ITensor(1.0) for v in vs])
t = TensorNetworkState(TensorNetwork(ts, g)); TNQS_.insert_virtualinds!(t; bond_dimension = 1)
t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{Float32})(t_bpc); dtype = datatype(t_bpc)
t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
Jt = Jd = Jh = 1.0
V = Dict(v1 => adapt(dtype)(vertex_gate(s[v1], Jt, hz + ϵ, dτ)), v2 => adapt(dtype)(vertex_gate(s[v2], Jt, hz - ϵ, dτ)))
B = [adapt(dtype)(f(s, Jt, Jh, Jd, 2*dτ)) for f in (se_nw_gate, sw_ne_gate, n_s_gate)]
B3x2 = adapt(dtype)(n_s_gate(s, Jt, Jh, Jd, 4*dτ))
kw = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)
function triangle_mags(t_bpc)
    ρ = thermal_rdm(t_bpc, s, [v1, (2,1), v2]); tr_r = ITensors.tr(ρ)
    za = sum(ITensors.tr(ρ * adapt(dtype)(ITensors.op("Z", s[v1][i])))[] for i in 1:3) / tr_r / 3
    zb = sum(ITensors.tr(ρ * adapt(dtype)(ITensors.op("Z", s[v2][i])))[] for i in 1:3) / tr_r / 3
    return -real(za), -real(zb)
end
nsteps = round(Int, beta_target / (4dτ))
res = Dict("betas" => Float64[], "bp_es" => Float64[], "mA" => Float64[], "mB" => Float64[], "eps" => [ϵ], "hz" => [hz], "dtau" => [dτ])
outfile = joinpath(OUT, "Pin12_Chi$(chi)h$(hz)eps$(ϵ).npz")
t0 = time()
for i in 1:nsteps
    for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
    global t_bpc = apply_gate_iTNS!(B[1], t_bpc, [v1, vms[1], v2], dtype; kw...)
    global t_bpc = apply_gate_iTNS!(B[2], t_bpc, [v1, vms[2], v2], dtype; kw...)
    global t_bpc = apply_gate_iTNS!(B3x2, t_bpc, [v1, vms[3], v2], dtype; kw...)
    global t_bpc = apply_gate_iTNS!(B[2], t_bpc, [v1, vms[2], v2], dtype; kw...)
    global t_bpc = apply_gate_iTNS!(B[1], t_bpc, [v1, vms[1], v2], dtype; kw...)
    for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
    global t_bpc = bp_update(t_bpc); rescale!(t_bpc)
    β = 4 * i * dτ; done = (time() - t0) / 3600 > wall
    if i % 5 == 0 || i == nsteps || done
        e, _ = energy(t_bpc, s, Jt, Jh, Jd, hz); mA, mB = triangle_mags(t_bpc)
        push!(res["betas"], β); push!(res["bp_es"], real(e)); push!(res["mA"], mA); push!(res["mB"], mB)
        i % 250 == 0 && (println("beta=$β e=$(real(e)) mA=$mA mB=$mB O=$(mA - mB) elapsed=$(round((time()-t0)/3600; digits=2))h"); flush(stdout))
        (i % 500 == 0 || i == nsteps || done) && npzwrite(outfile, res)
    end
    (done || i == nsteps) && break
end
