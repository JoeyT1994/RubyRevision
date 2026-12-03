# Resume cooling of a saved ruby-lattice thermal iTNS (two-site unit cell) to lower temperature.
# Uses the gates, Trotter step and measurements of ruby_lattice_ts_code.jl (functions copied verbatim
# into ruby_functions.jl). Writes only to ceph/Data/RubyLattice/Resubmission.
#
# usage: julia --project=<TNQS> ruby_resume.jl <statefile> <npz with log_zs up to beta0> <hz> <chi> <beta_target> <tag> [nlayers_benchmark]
include("ruby_functions.jl")

const OUTDIR = "/mnt/home/jtindall/ceph/Data/RubyLattice/Resubmission"

function resume(statefile, npzfile, hz, chi, beta_target, tag; nbench = 0)
    d = JLD2.load(statefile)
    t = d["density_matrix"]; s = d["sinds"]
    for v in vertices(t)
        setindex_preserve!(t, real(t[v]), v)   # stored as ComplexF64 with zero imaginary part
    end
    prev = npzread(npzfile)
    beta0 = last(prev["betas"]); log_z = last(prev["log_zs"])
    println("Loaded $(statefile): beta0 = $(beta0), log_z = $(log_z), maxdim = $(maxvirtualdim(t))"); flush(stdout)

    t_bpc = BeliefPropagationCache(t)
    t_bpc = adapt(CuArray{Float64})(t_bpc)
    dtype = datatype(t_bpc)
    t_bpc = TensorNetworkQuantumSimulator.update(t_bpc)
    rescale!(t_bpc)

    physical_vs = [(1,1), (3,1)]; v1, v2 = (1,1), (3,1)
    dτ = 0.002
    Jt, Jd, Jh = 1., 1., 1.
    single_site_gates = ITensor[]
    for v in physical_vs, k in 1:3
        push!(single_site_gates, ITensors.op("Rz", s[v][k]; θ = -im * hz * dτ))
    end
    intra_vertex_gates = ITensor[]
    for v in physical_vs
        push!(intra_vertex_gates, ITensors.op("Rxxyyzz", s[v][1], s[v][2]; θ = -0.5*im * Jt * dτ))
        push!(intra_vertex_gates, ITensors.op("Rxxyyzz", s[v][2], s[v][3]; θ = -0.5*im * Jt * dτ))
        push!(intra_vertex_gates, ITensors.op("Rxxyyzz", s[v][3], s[v][1]; θ = -0.5*im * Jt * dτ))
    end
    single_site_gates = [adapt(dtype)(real(g)) for g in single_site_gates]
    intra_vertex_gates = [adapt(dtype)(real(g)) for g in intra_vertex_gates]
    g_se_nw = adapt(dtype)(se_nw_gate(s, Jt, Jh, Jd, 2*dτ))
    g_sw_ne = adapt(dtype)(sw_ne_gate(s, Jt, Jh, Jd, 2*dτ))
    g_n_s = adapt(dtype)(n_s_gate(s, Jt, Jh, Jd, 2*dτ))
    apply_kwargs = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)

    betas, es, szs, log_zs, log_zs_lc = Float64[], Float64[], Float64[], Float64[], Float64[]
    nlayers = nbench > 0 ? nbench : round(Int, (beta_target - beta0) / (2*dτ))
    outfile = joinpath(OUTDIR, "BPChi$(chi)h$(hz)Beta$(beta0)to$(beta_target)$(tag).npz")
    t0 = time(); tprint = time()
    for i in 1:nlayers
        for (k, gate) in enumerate(single_site_gates)
            apply_gate_iTNS!(gate, t_bpc, k <= 3 ? [(1,1)] : [(3,1)], dtype; apply_kwargs...)
        end
        for (k, gate) in enumerate(intra_vertex_gates)
            apply_gate_iTNS!(gate, t_bpc, k <= 3 ? [(1,1)] : [(3,1)], dtype; apply_kwargs...)
        end
        t_bpc = apply_gate_iTNS!(g_se_nw, t_bpc, [v1, (2,1), v2], dtype; apply_kwargs...)
        t_bpc = apply_gate_iTNS!(g_sw_ne, t_bpc, [v1, (2,2), v2], dtype; apply_kwargs...)
        t_bpc = apply_gate_iTNS!(g_n_s, t_bpc, [v1, (2,3), v2], dtype; apply_kwargs...)
        if i % 2 == 0
            t_bpc = TensorNetworkQuantumSimulator.update(t_bpc)
            log_z += log(partitionfunction(t_bpc)) / 6
            rescale!(t_bpc)
        end
        if i % 10 == 0
            e, mag = energy(t_bpc, s, Jt, Jh, Jd, hz)
            w = loop_weight(t_bpc, s) - 1
            push!(betas, beta0 + 2*i*dτ); push!(es, real(e)); push!(szs, real(mag))
            push!(log_zs, log_z); push!(log_zs_lc, log_z + 0.5*real(w))
            if time() - tprint > 300 || nbench > 0
                println("beta = $(last(betas))  e = $(real(e))  m = $(real(mag))  logZ = $(log_z)  w = $(real(w))  elapsed = $(round(time()-t0; digits=1)) s"); flush(stdout)
                tprint = time()
            end
        end
        if i % 2500 == 0 || i == nlayers
            npzwrite(outfile, betas = betas, bp_es = es, bp_szs = szs, log_zs = log_zs, log_zs_lc = log_zs_lc)
        end
    end
    println("done: $(nlayers) layers in $(round(time()-t0; digits=1)) s"); flush(stdout)
    if nbench == 0
        t_save = adapt(Vector{Float64})(t_bpc)
        JLD2.save(joinpath(OUTDIR, "state_h$(hz)Chi$(chi)Beta$(beta_target)$(tag).jld2"), Dict("density_matrix" => network(t_save), "sinds" => s))
    end
end

statefile, npzfile = ARGS[1], ARGS[2]
hz, chi, beta_target, tag = parse(Float64, ARGS[3]), parse(Int, ARGS[4]), parse(Float64, ARGS[5]), ARGS[6]
nbench = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : 0
resume(statefile, npzfile, hz, chi, beta_target, tag; nbench)
