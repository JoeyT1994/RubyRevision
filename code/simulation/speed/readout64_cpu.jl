# Float64 readout (energy64, with Float64 BP sweeps) of a saved Float32 state with its messages, on the CPU.
# usage: julia readout64_cpu.jl <state.jld2> <hz>
include(joinpath(@__DIR__, "..", "ruby_fast.jl")); include(joinpath(@__DIR__, "energy64.jl"))
using LinearAlgebra; BLAS.set_num_threads(Threads.nthreads())
t, s = load_state(ARGS[1]); hz = parse(Float64, ARGS[2]); msgs = JLD2.load(ARGS[1])
b = adapt(Vector{Float32})(BeliefPropagationCache(t)); dt = datatype(b)
for (e, m) in zip(msgs["msg_edges"], msgs["msg_tensors"]); setmessage!(b, e, adapt(dt)(m)); end
tt = @elapsed r = energy64(b, s, 1.0, 1.0, 1.0, hz)
println(basename(ARGS[1]), ": e64 = ", r[1], "  m = ", r[2], "  rounds ", r[3].es, "  ($(round(tt; digits = 1)) s)")
