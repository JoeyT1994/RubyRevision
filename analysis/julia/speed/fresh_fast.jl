# Production two-site cooling for large D (e.g. 256): fresh.jl with the QR of the bond update replaced by Float32
# shifted CholeskyQR3 (cholqr.jl; GEMMs + triangular solves, no Float64; validated against an all-Float64 run in validate_cq.log),
# cuTENSOR contractions when available (USE_CT=1, stacked environment cutensor_env), and the loop weight measured only
# where it is needed: s_LC = s_BP + Δ − β dΔ/dβ is local in β, so Δ is sampled densely only in windows around the
# temperatures we report (β = 100, 200, ...) and sparsely elsewhere. If the loop weight does not fit in GPU memory it
# is recorded as NaN and the run continues; states are saved at the window centres for an offline evaluation.
# Checkpoints (overwritten) every CKPT_H hours so a chained job can resume.
# usage: julia fresh_fast.jl <hz> <chi> <beta_target> <dtau> <wall_hours> [<checkpoint.jld2> <beta0>]
const USE_CT = get(ENV, "USE_CT", "1") == "1"
USE_CT && @eval using cuTENSOR
include(joinpath(@__DIR__, "..", "ruby_fast.jl"))
include(joinpath(@__DIR__, "fast_lib.jl"))
include(joinpath(@__DIR__, "cholqr.jl"))
include(joinpath(@__DIR__, "lw_lean.jl"))
include(joinpath(@__DIR__, "energy64.jl"))
const FAST = get(ENV, "FAST", "cq")   # "cq": Float32 CholeskyQR3 (validate_cq.log), "1": Float64 Gram, "0": standard QR
const OUT = get(ENV, "OUT", "/mnt/home/jtindall/ceph/Data/Ruby/Resubmission")
const CKPT_H = parse(Float64, get(ENV, "CKPT_H", "3"))
const WINDOWS = parse.(Float64, split(get(ENV, "LC_WINDOWS", "100 200 300 400 500")))
const HALFW = parse(Float64, get(ENV, "LC_HALFWIDTH", "6"))
const LW_EVERY = parse(Int, get(ENV, "LW_EVERY", "5"))       # loop weight every LW_EVERY steps inside a window
const LW_LEAN = get(ENV, "LW_LEAN", "1") == "1"              # lw_lean.jl (fits D = 256 on an H100); "0": loop_weight
# LC_SPEC = "lo:hi:every ..." (beta ranges and loop-weight cadence in steps) replaces LC_WINDOWS/LC_HALFWIDTH/LW_EVERY;
# with it no window-centre states are saved (the final checkpoint is kept). LW_SPARSE: sparse loop weight every n steps.
const LC_SPEC = [parse.(Float64, split(x, ":")) for x in split(get(ENV, "LC_SPEC", ""))]
const LW_SPARSE = parse(Int, get(ENV, "LW_SPARSE", "250"))
# Readout: the Float32 GPU contraction of the BP density matrices biases the energy by ~5e-6 J at low T (energy64.jl), which the
# thermodynamic integration multiplies by beta. E64=1 (default) measures energy and magnetisation in Float64 from the
# Float32 state, after Float64 BP sweeps of the messages; the Float32 readout is also recorded every E32_EVERY-th measurement
# ("bp_es32") to document the bias. MEAS_EVERY: steps between measurements for beta >= 10 (default 5; every step below).
const E64 = get(ENV, "E64", "1") == "1"
const E32_EVERY = parse(Int, get(ENV, "E32_EVERY", "5"))
const MEAS_EVERY = parse(Int, get(ENV, "MEAS_EVERY", "5"))
const LW_EARLY = parse(Float64, get(ENV, "LW_EARLY", "2"))   # loop weight at every measurement below this beta
const BP0_BLOCKS = parse(Int, get(ENV, "BP0_BLOCKS", "0"))   # extra BP blocks (5 iterations each) when no messages are restored
println("cuTENSOR: ", Base.get_extension(ITensors.NDTensors, :NDTensorscuTENSORExt) !== nothing, "  fast update: ", FAST); flush(stdout)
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
const PREC = get(ENV, "PREC", "32") == "64" ? Float64 : Float32   # PREC=64: same algorithm in Float64 (precision test)
t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{PREC})(t_bpc); dtype = datatype(t_bpc)
# Restore the BP messages saved with the checkpoint: a fresh BP solve converges very slowly to them, and restarting with
# re-solved messages perturbs the state (energy +2e-4 at β = 42, D = 256, relaxing over Δβ ≈ 10). Old checkpoints have none.
msgs = length(ARGS) >= 7 ? JLD2.load(ARGS[6]) : Dict()
if haskey(msgs, "msg_edges")
    for (e, m) in zip(msgs["msg_edges"], msgs["msg_tensors"]); setmessage!(t_bpc, e, adapt(dtype)(m)); end
    println("restored $(length(msgs["msg_edges"])) BP messages from the checkpoint"); flush(stdout)
else
    t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
    for b in 1:BP0_BLOCKS
        global t_bpc, d = TNQS_._update(t_bpc; maxiter = 5, tolerance = 1e-9); rescale!(t_bpc)
        println("BP block $b: ", d); flush(stdout)
        abs(d[end]) < 1e-9 && break
    end
end
msgs = nothing
Jt = Jd = Jh = 1.0
V = Dict(v => adapt(dtype)(vertex_gate(s[v], Jt, hz, dτ)) for v in (v1, v2))
B = [adapt(dtype)(f(s, Jt, Jh, Jd, 2*dτ)) for f in (se_nw_gate, sw_ne_gate, n_s_gate)]
B3x2 = adapt(dtype)(n_s_gate(s, Jt, Jh, Jd, 4*dτ))
kw = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)
ag! = FAST == "cq" ? apply_gate_iTNS_cq! : FAST == "1" ? apply_gate_iTNS_fast! : apply_gate_iTNS!
nsteps = round(Int, (beta_target - beta0) / (4dτ))
const NMEAS = Ref(0); const E64CONV = Ref(NaN)   # last change of the energy over the Float64 BP sweeps of the readout
function measure()
    NMEAS[] += 1
    e32 = (!E64 || (E32_EVERY > 0 && NMEAS[] % E32_EVERY == 0)) ? energy(t_bpc, s, Jt, Jh, Jd, hz) : (NaN, NaN)
    E64 || return real(e32[1]), real(e32[2]), real(e32[1]), 0.0
    for attempt in 1:2
        try
            e, m, info = energy64(t_bpc, s, Jt, Jh, Jd, hz); E64CONV[] = info.conv
            return real(e), real(m), real(e32[1]), 1.0
        catch err
            println("Float64 readout failed (attempt $attempt): ", sprint(showerror, err)[1:min(end, 300)]); flush(stdout)
            GC.gc(true); CUDA.reclaim()
        end
    end
    isnan(e32[1]) && (e32 = energy(t_bpc, s, Jt, Jh, Jd, hz))
    return real(e32[1]), real(e32[2]), real(e32[1]), 0.0     # fall back to the Float32 readout, flagged in "readout64"
end
res = Dict("bp_es32" => Float64[], "readout64" => Float64[], "e64_conv" => Float64[], "betas" => Float64[], "bp_es" => Float64[], "bp_szs" => Float64[], "delta_lc" => Float64[], "maxdim" => Float64[], "dtau" => [dτ], "beta0" => [beta0])
if beta0 == 0.0
    e, mag, e32, r64 = measure(); push!(res["bp_es32"], e32); push!(res["readout64"], r64); push!(res["e64_conv"], E64CONV[])
    push!(res["betas"], 0.0); push!(res["bp_es"], real(e)); push!(res["bp_szs"], real(mag)); push!(res["delta_lc"], 0.0); push!(res["maxdim"], 1.0)
end
tag = "Chi$(chi)h$(hz)Beta$(round(beta0; digits=2))to$(beta_target)_$(PREC == Float64 ? "F64" : "F32")_2ndorder_fast"
outfile = joinpath(OUT, "Fresh_$tag.npz")
function savestate(f)
    tsave = adapt(Vector{Float32})(t_bpc); M = messages(tsave); es = collect(keys(M))
    JLD2.save(f, Dict("density_matrix" => network(tsave), "sinds" => s, "msg_edges" => es, "msg_tensors" => [M[e] for e in es]))
end
function lw()
    try
        return 0.5 * (real((LW_LEAN ? loop_weight_lean : loop_weight)(t_bpc, s)) - 1)
    catch err
        println("loop weight failed: ", get(ENV, "LW_DEBUG", "0") == "1" ? sprint(showerror, err, catch_backtrace())[1:min(end, 6000)] : sprint(showerror, err)[1:min(end, 200)]); flush(stdout); CUDA.reclaim(); return NaN
    end
end
t0 = time(); tck = time(); lastckpt = ""; saved_centres = Set{Float64}()
for i in 1:nsteps
    for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
    for (gt, vm) in ((B[1], vms[1]), (B[2], vms[2]), (B3x2, vms[3]), (B[2], vms[2]), (B[1], vms[1]))
        global t_bpc = ag!(gt, t_bpc, [v1, vm, v2], dtype; kw...)
    end
    for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
    global t_bpc = bp_update(t_bpc); rescale!(t_bpc)
    β = beta0 + 4*i*dτ
    done = (time() - t0) / 3600 > wall
    every = β < 10 ? 1 : MEAS_EVERY
    inwin = isempty(LC_SPEC) ? any(c -> abs(β - c) <= HALFW + 1e-9, WINDOWS) : any(w -> w[1] - 1e-9 <= β <= w[2] + 1e-9, LC_SPEC)
    lwnow = isempty(LC_SPEC) ? (inwin && i % LW_EVERY == 0) : any(w -> w[1] - 1e-9 <= β <= w[2] + 1e-9 && i % Int(w[3]) == 0, LC_SPEC)
    if i % every == 0 || i == nsteps || done
        e, mag, e32, r64 = measure(); push!(res["bp_es32"], e32); push!(res["readout64"], r64); push!(res["e64_conv"], E64CONV[])
        Δ = (lwnow || β < LW_EARLY || i % LW_SPARSE == 0 || i == nsteps) ? lw() : NaN
        push!(res["betas"], β); push!(res["bp_es"], real(e)); push!(res["bp_szs"], real(mag)); push!(res["delta_lc"], Δ); push!(res["maxdim"], maxvirtualdim(t_bpc))
        (i % 50 == 0 || inwin) && (println("beta=$β e=$(real(e)) e32=$e32 m=$(real(mag)) Δ=$Δ D=$(maxvirtualdim(t_bpc)) elapsed=$(round((time()-t0)/3600; digits=2))h"); flush(stdout))
        (i % 100 == 0 || inwin || i == nsteps || done) && npzwrite(outfile, res)
    end
    for c in (isempty(LC_SPEC) ? WINDOWS : Float64[])   # keep the state at each window centre
        if abs(β - c) < 2dτ && c ∉ saved_centres
            savestate(joinpath(OUT, "state_fast_h$(hz)Chi$(chi)Beta$(round(β; digits=2))_F32.jld2")); push!(saved_centres, c)
            println("saved state at beta = $β"); flush(stdout)
        end
    end
    if done || i == nsteps || (time() - tck) / 3600 > CKPT_H
        f = joinpath(OUT, "ckpt_fast_h$(hz)Chi$(chi)Beta$(round(β; digits=2))_F32.jld2"); savestate(f)
        lastckpt != "" && lastckpt != f && rm(lastckpt; force = true); global lastckpt = f; global tck = time()
        println("checkpoint at beta = $β ($f)"); flush(stdout)
    end
    (done || i == nsteps) && break
end
