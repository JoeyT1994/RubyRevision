using cuTENSOR
include(joinpath(@__DIR__, "..", "ruby_fast.jl"))
include(joinpath(@__DIR__, "lw_lean.jl"))
t, s = load_state(ARGS[1])
t_bpc = adapt(CuArray{get(ENV,"T64","0")=="1" ? Float64 : Float32})(BeliefPropagationCache(t))
for it in 1:parse(Int, get(ENV, "NBP", "20"))
    global t_bpc, d = TNQS_._update(t_bpc; maxiter = 5, tolerance = 1e-8); rescale!(t_bpc)
    println("BP block $it: ", d); flush(stdout)
end
CUDA.reclaim(); println("mem before: ", CUDA.used_memory() / 2^30, " GiB")
for f in (loop_weight_lean, loop_weight_lean)
    GC.gc(true); CUDA.reclaim()
    tt = @elapsed w = f(t_bpc, s)
    println("lean: ", w, "  ", tt, " s"); flush(stdout)
end
if get(ENV, "ORIG", "1") == "1"
    GC.gc(true); CUDA.reclaim()
    tt = @elapsed w = loop_weight(t_bpc, s); println("orig: ", w, "  ", tt, " s")
end
