# H100 benchmark: seconds per second-order step at D = 196 and 256 for the standard and fast bond updates,
# with cuTENSOR loaded or not (USE_CT), plus energy / loop-weight cost and peak GPU memory.
USE_CT = get(ENV, "USE_CT", "1") == "1"
USE_CT && @eval using cuTENSOR
include(joinpath(@__DIR__, "..", "ruby_fast.jl"))
include(joinpath(@__DIR__, "fast_lib.jl"))
println("cuTENSOR: ", Base.get_extension(ITensors.NDTensors, :NDTensorscuTENSORExt) !== nothing); flush(stdout)
t, s = load_state("/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/state_fresh_h0.0Chi196Beta500.0_F32.jld2")
v1, v2, vms = (1,1), (3,1), ((2,1), (2,2), (2,3)); Jt = Jd = Jh = 1.0; hz = 0.0; dτ = 0.01
function steps!(t_bpc, chi, n, fast, dtype, s)
    V = Dict(v => adapt(dtype)(vertex_gate(s[v], Jt, hz, dτ)) for v in (v1, v2))
    B = [adapt(dtype)(f(s, Jt, Jh, Jd, 2*dτ)) for f in (se_nw_gate, sw_ne_gate, n_s_gate)]
    B3x2 = adapt(dtype)(n_s_gate(s, Jt, Jh, Jd, 4*dτ))
    kw = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)
    ag! = fast ? apply_gate_iTNS_fast! : apply_gate_iTNS!
    tg, tb = 0.0, 0.0
    for i in 1:n
        CUDA.synchronize(); t0 = time()
        for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
        for (g, vm) in ((B[1], vms[1]), (B[2], vms[2]), (B3x2, vms[3]), (B[2], vms[2]), (B[1], vms[1]))
            t_bpc = ag!(g, t_bpc, [v1, vm, v2], dtype; kw...)
        end
        for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
        CUDA.synchronize(); t1 = time()
        t_bpc = bp_update(t_bpc); rescale!(t_bpc)
        CUDA.synchronize(); t2 = time()
        if i > 1; tg += t1 - t0; tb += t2 - t1; end
    end
    return t_bpc, tg / (n - 1), tb / (n - 1)
end
CONFIGS = USE_CT ? [(196, false), (196, true), (256, false), (256, true)] : [(196, false)]
for (chi, fast) in CONFIGS
    t_bpc = BeliefPropagationCache(deepcopy(t)); t_bpc = adapt(CuArray{Float32})(t_bpc); dtype = datatype(t_bpc)
    t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc); CUDA.reclaim()
    t_bpc, tg, tb = steps!(t_bpc, chi, 4, fast, dtype, s)
    CUDA.synchronize(); t0 = time(); e = energy(t_bpc, s, Jt, Jh, Jd, hz); CUDA.synchronize(); te = time() - t0
    println("D=$chi fast=$fast (D reached $(maxvirtualdim(t_bpc))): gates $(round(tg; digits=2)) s + BP $(round(tb; digits=2)) s per step; energy $(round(te; digits=2)) s; e = $(real(first(e)))"); flush(stdout)
    if fast
        try
            CUDA.synchronize(); t0 = time(); w = loop_weight(t_bpc, s); CUDA.synchronize()
            println("   loop_weight $(round(time() - t0; digits=1)) s")
        catch err
            println("   loop_weight failed: ", sprint(showerror, err)[1:min(end, 200)])
        end
    end
    println("   ", CUDA.memory_status()); flush(stdout)
    t_bpc = nothing; GC.gc(true); CUDA.reclaim()
end
