# Library: resume cooling of a saved ruby-lattice thermal iTNS (two-site cell) with the gates and
# measurements of ruby_lattice_ts_code.jl (copied verbatim into ruby_functions.jl).
include("ruby_functions.jl")
ITensors.disable_warn_order()
const OUTDIR = "/mnt/home/jtindall/ceph/Data/RubyLattice/Resubmission"

function load_state(statefile)
    d = JLD2.load(statefile)
    t = d["density_matrix"]; s = d["sinds"]
    for v in vertices(t)
        setindex_preserve!(t, real(t[v]), v)
    end
    return t, s
end

"""Cool for `nlayers` layers of step dτ (β increases by 2dτ per layer). Measures energy, magnetization
and BP / loop-corrected log Z every `measure_every` layers. Returns the measurement series and timings."""
function cool!(t, s, hz, chi, beta0, log_z; dτ = 0.002, nlayers = 10, measure_every = 10, outfile = nothing, verbose = true, T = Float64, fastbp = false)
    t_bpc = BeliefPropagationCache(t)
    t_bpc = adapt(CuArray{T})(t_bpc)
    dtype = datatype(t_bpc)
    t_bpc = TensorNetworkQuantumSimulator.update(t_bpc); rescale!(t_bpc)
    physical_vs = [(1,1), (3,1)]; v1, v2 = (1,1), (3,1)
    Jt, Jd, Jh = 1., 1., 1.
    ssg = ITensor[]; ivg = ITensor[]
    for v in physical_vs, k in 1:3
        push!(ssg, ITensors.op("Rz", s[v][k]; θ = -im * hz * dτ))
    end
    for v in physical_vs
        push!(ivg, ITensors.op("Rxxyyzz", s[v][1], s[v][2]; θ = -0.5*im * Jt * dτ))
        push!(ivg, ITensors.op("Rxxyyzz", s[v][2], s[v][3]; θ = -0.5*im * Jt * dτ))
        push!(ivg, ITensors.op("Rxxyyzz", s[v][3], s[v][1]; θ = -0.5*im * Jt * dτ))
    end
    ssg = [adapt(dtype)(real(g)) for g in ssg]; ivg = [adapt(dtype)(real(g)) for g in ivg]
    g1 = adapt(dtype)(se_nw_gate(s, Jt, Jh, Jd, 2*dτ)); g2 = adapt(dtype)(sw_ne_gate(s, Jt, Jh, Jd, 2*dτ)); g3 = adapt(dtype)(n_s_gate(s, Jt, Jh, Jd, 2*dτ))
    kw = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)
    res = Dict("betas" => Float64[], "bp_es" => Float64[], "bp_szs" => Float64[], "log_zs" => Float64[], "log_zs_lc" => Float64[])
    tgate, tmeas = 0.0, 0.0
    for i in 1:nlayers
        tg = time()
        for (k, g) in enumerate(ssg); apply_gate_iTNS!(g, t_bpc, k <= 3 ? [(1,1)] : [(3,1)], dtype; kw...); end
        for (k, g) in enumerate(ivg); apply_gate_iTNS!(g, t_bpc, k <= 3 ? [(1,1)] : [(3,1)], dtype; kw...); end
        t_bpc = apply_gate_iTNS!(g1, t_bpc, [v1, (2,1), v2], dtype; kw...)
        t_bpc = apply_gate_iTNS!(g2, t_bpc, [v1, (2,2), v2], dtype; kw...)
        t_bpc = apply_gate_iTNS!(g3, t_bpc, [v1, (2,3), v2], dtype; kw...)
        if i % 2 == 0
            t_bpc = fastbp ? first(TensorNetworkQuantumSimulator._update(t_bpc; maxiter = 5, tolerance = 1e-6)) : TensorNetworkQuantumSimulator.update(t_bpc)
            log_z += log(partitionfunction(t_bpc)) / 6
            rescale!(t_bpc)
        end
        CUDA.synchronize(); tgate += time() - tg
        if i % measure_every == 0
            tm = time()
            e, mag = energy(t_bpc, s, Jt, Jh, Jd, hz); w = loop_weight(t_bpc, s) - 1
            CUDA.synchronize(); tmeas += time() - tm
            push!(res["betas"], beta0 + 2*i*dτ); push!(res["bp_es"], real(e)); push!(res["bp_szs"], real(mag))
            push!(res["log_zs"], log_z); push!(res["log_zs_lc"], log_z + 0.5*real(w))
            verbose && (println("  beta=$(last(res["betas"])) e=$(real(e)) m=$(real(mag)) gate_time=$(round(tgate;digits=1))s meas_time=$(round(tmeas;digits=1))s"); flush(stdout))
            if outfile !== nothing && (i % (50*measure_every) == 0 || i == nlayers)
                npzwrite(outfile, res)
            end
        end
    end
    return res, t_bpc, log_z, tgate, tmeas
end
