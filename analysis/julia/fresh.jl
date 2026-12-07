# Two-site cooling from β = 0 (or from a checkpoint) in Float32 with the second-order step of ruby_fast.jl.
# Free energies are NOT taken from accumulated log Z (Trotter O(dτ²) offsets and Float32 drift bias it at the
# 1e-5–1e-4 level per unit β); instead we save the energy and the loop correction Δ = ½(loop_weight − 1) and
# obtain s_BP = ln2 + βe − ∫e dβ and s_LC = s_BP + Δ − β dΔ/dβ in post-processing (analysis/ruby_data.py).
# usage: julia fresh.jl <hz> <chi> <beta_target> <dtau> <wall_hours> [<checkpoint.jld2> <beta0>]
include("ruby_fast.jl")
include("loop_obs.jl")
const LCMAG = get(ENV, "LCMAG", "0") == "1"     # also store the loop-corrected magnetization (loop_obs.jl)
const OUT = "/mnt/home/jtindall/ceph/Data/Ruby/Resubmission"
hz, chi, beta_target, dτ, wall = parse(Float64, ARGS[1]), parse(Int, ARGS[2]), parse(Float64, ARGS[3]), parse(Float64, ARGS[4]), parse(Float64, ARGS[5])
v1, v2, vms = (1,1), (3,1), ((2,1), (2,2), (2,3))
if length(ARGS) >= 7
    t, s = load_state(ARGS[6]); beta0 = parse(Float64, ARGS[7])
else
    g = unit_cell(3); vs = collect(vertices(g))
    s = Dictionary(vs, [v ∉ vms ? [Index(2, "S=1/2") for _ in 1:6] : Index[] for v in vs])
    ts = Dictionary(vs, [v ∉ vms ? ITensors.delta(s[v][1], s[v][4]) * ITensors.delta(s[v][2], s[v][5]) * ITensors.delta(s[v][3], s[v][6]) : ITensor(1.0) for v in vs])
    t = TensorNetworkState(TensorNetwork(ts, g)); TNQS_.insert_virtualinds!(t; bond_dimension = 1); beta0 = 0.0
end
const PREC = get(ENV, "PREC", "32") == "64" ? Float64 : Float32
t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{PREC})(t_bpc); dtype = datatype(t_bpc)
t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
Jt = Jd = Jh = 1.0
V = Dict(v => adapt(dtype)(vertex_gate(s[v], Jt, hz, dτ)) for v in (v1, v2))
B = [adapt(dtype)(f(s, Jt, Jh, Jd, 2*dτ)) for f in (se_nw_gate, sw_ne_gate, n_s_gate)]
B3x2 = adapt(dtype)(n_s_gate(s, Jt, Jh, Jd, 4*dτ))
kw = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)
nsteps = round(Int, (beta_target - beta0) / (4dτ))
res = Dict("betas" => Float64[], "bp_es" => Float64[], "bp_szs" => Float64[], "delta_lc" => Float64[], "mag_lc" => Float64[], "mag_bpl" => Float64[], "maxdim" => Float64[], "dtau" => [dτ], "beta0" => [beta0])
if beta0 == 0.0
    e, mag = energy(t_bpc, s, Jt, Jh, Jd, hz)
    push!(res["betas"], 0.0); push!(res["bp_es"], real(e)); push!(res["bp_szs"], real(mag)); push!(res["delta_lc"], 0.0); push!(res["mag_lc"], real(mag)); push!(res["mag_bpl"], real(mag)); push!(res["maxdim"], 1.0)
end
outfile = joinpath(OUT, "Fresh_Chi$(chi)h$(hz)Beta$(beta0)to$(beta_target)_F$(PREC == Float64 ? 64 : 32)_2ndorder.npz")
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
    β = beta0 + 4*i*dτ
    done = (time() - t0) / 3600 > wall
    every = (β < 10 && get(ENV, "NOLC", "0") != "1" && get(ENV, "EVERY5", "0") != "1") ? 1 : 5   # resolve the high-temperature energy for the integration
    if i % every == 0 || i == nsteps || done
        e, mag = energy(t_bpc, s, Jt, Jh, Jd, hz); Δ = get(ENV, "NOLC", "0") == "1" ? NaN : 0.5 * (real(loop_weight(t_bpc, s)) - 1)
        push!(res["betas"], β); push!(res["bp_es"], real(e)); push!(res["bp_szs"], real(mag)); push!(res["delta_lc"], Δ)
        if LCMAG
            mb, ml, _ = loop_corrected_mag(t_bpc, s); push!(res["mag_bpl"], mb); push!(res["mag_lc"], ml)
        else
            push!(res["mag_bpl"], NaN); push!(res["mag_lc"], NaN)
        end
        push!(res["maxdim"], maxvirtualdim(t_bpc))
        i % (50 * every) == 0 && (println("beta=$β e=$(real(e)) m=$(real(mag)) Δ=$Δ D=$(maxvirtualdim(t_bpc)) elapsed=$(round((time()-t0)/3600; digits=2))h"); flush(stdout))
        (i % (100 * every) == 0 || i == nsteps || done) && npzwrite(outfile, res)
    end
    if done || i == nsteps
        tsave = adapt(Vector{PREC})(t_bpc)
        JLD2.save(joinpath(OUT, "state_fresh_h$(hz)Chi$(chi)Beta$(round(β; digits=2))_F$(PREC == Float64 ? 64 : 32).jld2"), Dict("density_matrix" => network(tsave), "sinds" => s))
        println("saved state at beta = $β"); flush(stdout)
        break
    end
end
