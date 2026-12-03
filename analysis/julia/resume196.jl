# Two-site resume in Float32 with the second-order step (ruby_fast.jl), with a wall-clock limit and checkpoints.
# usage: julia resume196.jl <hz> <chi> <beta_target> <dtau> <wall_hours>
include("ruby_fast.jl")
const OUT = "/mnt/home/jtindall/ceph/Data/Ruby/Resubmission"
R = "/mnt/home/jtindall/ceph/Data/RubyLattice"
hz, chi, beta_target, dτ, wall = parse(Float64, ARGS[1]), parse(Int, ARGS[2]), parse(Float64, ARGS[3]), parse(Float64, ARGS[4]), parse(Float64, ARGS[5])
statefile = "$R/ThermalStatesFullDiagram/h$(hz)Chi$(chi)Beta100.0.jld2"
prev = npzread("$R/ThermalStateResultsFullDiagram/BPChi$(chi)h$(hz)Beta100.0CorrLength.npz")
beta0, lz0 = last(prev["betas"]), last(prev["log_zs"])
t, s = load_state(statefile)
println("loaded $statefile, beta0 = $beta0, logZ0 = $lz0"); flush(stdout)
t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{Float32})(t_bpc); dtype = datatype(t_bpc)
t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
v1, v2 = (1,1), (3,1); Jt = Jd = Jh = 1.0
V = Dict(v => adapt(dtype)(vertex_gate(s[v], Jt, hz, dτ)) for v in (v1, v2))
B = [adapt(dtype)(f(s, Jt, Jh, Jd, 2*dτ)) for f in (se_nw_gate, sw_ne_gate, n_s_gate)]
B3x2 = adapt(dtype)(n_s_gate(s, Jt, Jh, Jd, 4*dτ))
vms = ((2,1), (2,2), (2,3)); kw = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)
nsteps = round(Int, (beta_target - beta0) / (4dτ))
res = Dict("betas" => Float64[], "bp_es" => Float64[], "bp_szs" => Float64[], "log_zs" => Float64[], "log_zs_lc" => Float64[], "dtau" => [dτ])
outfile = joinpath(OUT, "BPChi$(chi)h$(hz)Beta$(beta0)to$(beta_target)_F32_2ndorder.npz")
log_z = lz0; t0 = time(); measure_every = 5
for i in 1:nsteps
    for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
    global t_bpc = apply_gate_iTNS!(B[1], t_bpc, [v1, vms[1], v2], dtype; kw...)
    global t_bpc = apply_gate_iTNS!(B[2], t_bpc, [v1, vms[2], v2], dtype; kw...)
    global t_bpc = apply_gate_iTNS!(B3x2, t_bpc, [v1, vms[3], v2], dtype; kw...)
    global t_bpc = apply_gate_iTNS!(B[2], t_bpc, [v1, vms[2], v2], dtype; kw...)
    global t_bpc = apply_gate_iTNS!(B[1], t_bpc, [v1, vms[1], v2], dtype; kw...)
    for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
    global t_bpc = bp_update(t_bpc)
    global log_z += log(partitionfunction(t_bpc)) / 6
    rescale!(t_bpc)
    done = (time() - t0) / 3600 > wall
    if i % measure_every == 0 || i == nsteps || done
        e, mag = energy(t_bpc, s, Jt, Jh, Jd, hz); w = loop_weight(t_bpc, s) - 1
        push!(res["betas"], beta0 + 4*i*dτ); push!(res["bp_es"], real(e)); push!(res["bp_szs"], real(mag))
        push!(res["log_zs"], log_z); push!(res["log_zs_lc"], log_z + 0.5*real(w))
        println("beta=$(last(res["betas"])) e=$(real(e)) m=$(real(mag)) logZ=$log_z elapsed=$(round((time()-t0)/3600; digits=2))h"); flush(stdout)
        (i % (20 * measure_every) == 0 || i == nsteps || done) && npzwrite(outfile, res)
    end
    if done || i == nsteps
        tsave = adapt(Vector{Float32})(t_bpc)
        JLD2.save(joinpath(OUT, "state_h$(hz)Chi$(chi)Beta$(last(res["betas"]))_F32_2ndorder.jld2"), Dict("density_matrix" => network(tsave), "sinds" => s))
        println("saved state at beta = $(last(res["betas"]))"); flush(stdout)
        break
    end
end
