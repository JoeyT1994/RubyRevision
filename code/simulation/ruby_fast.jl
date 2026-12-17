# Optimised cooling loop: Float32, BP updates without re-searching contraction sequences,
# exact triangle (vertex) gates and a symmetric (second-order) Trotter step.
include("ruby_resume_lib.jl")
const TNQS_ = TensorNetworkQuantumSimulator

"""Exact exp(-dτ H_v) for one triangle, H_v = Jt Σ S_i·S_j + hz Σ S^z_i (sign convention of the Rz gates in ruby_lattice_ts_code.jl)."""
function vertex_gate(sv, Jt, hz, dτ)
    a, b, c = sv[1], sv[2], sv[3]
    I3(x, y, z) = ITensors.op("I", x) * ITensors.op("I", y) * ITensors.op("I", z)
    Hv = Jt * (ITensors.op("sisj", a, b) * ITensors.op("I", c) + ITensors.op("sisj", b, c) * ITensors.op("I", a) + ITensors.op("sisj", a, c) * ITensors.op("I", b))
    Hv += hz * 0.5 * (ITensors.op("Z", a) * ITensors.op("I", b) * ITensors.op("I", c) + ITensors.op("I", a) * ITensors.op("Z", b) * ITensors.op("I", c) + ITensors.op("I", a) * ITensors.op("I", b) * ITensors.op("Z", c))
    return ITensors.exp(-dτ * Hv)
end

const BP_ITERS = parse(Int, get(ENV, "BP_ITERS", "5")); const BP_TOL = parse(Float64, get(ENV, "BP_TOL", "1e-6"))
bp_update(bpc) = first(TNQS_._update(bpc; maxiter = BP_ITERS, tolerance = BP_TOL))

"""Second-order cooling. Each step applies V(dτ) B1 B2 B3(2dτ) B2 B1 V(dτ), raising β by 4dτ.
Measurements every `measure_every` steps. Set `T` to Float32 or Float64."""
function cool_fast!(t, s, hz, chi, beta0, log_z; dτ = 0.005, nsteps = 10, measure_every = 1, T = Float32, outfile = nothing, verbose = true, energy_every = 1)
    t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{T})(t_bpc); dtype = datatype(t_bpc)
    t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
    v1, v2 = (1,1), (3,1); Jt = Jd = Jh = 1.0
    V = Dict(v => adapt(dtype)(vertex_gate(s[v], Jt, hz, dτ)) for v in (v1, v2))
    B = [adapt(dtype)(f(s, Jt, Jh, Jd, 2*dτ)) for f in (se_nw_gate, sw_ne_gate, n_s_gate)]          # exp(-dτ H_bond)
    B3x2 = adapt(dtype)(n_s_gate(s, Jt, Jh, Jd, 4*dτ))                                                   # exp(-2dτ H_bond)
    vms = ((2,1), (2,2), (2,3))
    kw = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)
    res = Dict("betas" => Float64[], "bp_es" => Float64[], "bp_szs" => Float64[], "log_zs" => Float64[], "log_zs_lc" => Float64[])
    tstep = 0.0
    for i in 1:nsteps
        t0 = time()
        for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
        t_bpc = apply_gate_iTNS!(B[1], t_bpc, [v1, vms[1], v2], dtype; kw...)
        t_bpc = apply_gate_iTNS!(B[2], t_bpc, [v1, vms[2], v2], dtype; kw...)
        t_bpc = apply_gate_iTNS!(B3x2, t_bpc, [v1, vms[3], v2], dtype; kw...)
        t_bpc = apply_gate_iTNS!(B[2], t_bpc, [v1, vms[2], v2], dtype; kw...)
        t_bpc = apply_gate_iTNS!(B[1], t_bpc, [v1, vms[1], v2], dtype; kw...)
        for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
        t_bpc = bp_update(t_bpc)
        log_z += log(partitionfunction(t_bpc)) / 6
        rescale!(t_bpc)
        CUDA.synchronize(); tstep += time() - t0
        if i % measure_every == 0
            e, mag = (i % (measure_every * energy_every) == 0) ? energy(t_bpc, s, Jt, Jh, Jd, hz) : (NaN, NaN)
            w = loop_weight(t_bpc, s) - 1
            push!(res["betas"], beta0 + 4*i*dτ); push!(res["bp_es"], real(e)); push!(res["bp_szs"], real(mag))
            push!(res["log_zs"], log_z); push!(res["log_zs_lc"], log_z + 0.5*real(w))
            verbose && (println("  beta=$(last(res["betas"])) e=$(real(e)) logZ=$log_z step_time=$(round(tstep/i; digits=3))s"); flush(stdout))
            outfile !== nothing && (i % (20 * measure_every) == 0 || i == nsteps) && npzwrite(outfile, res)
        end
    end
    return res, t_bpc, log_z, tstep / nsteps
end
