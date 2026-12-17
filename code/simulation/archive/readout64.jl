# Float64 readout of a Float32 state: is the Float32 error in the measurement or in the state?
# Loads a saved state with its BP messages, and measures the energy (i) in Float32 as in the run, (ii) with state and
# messages promoted to Float64, (iii) after NBP further BP sweeps in Float64. Runs on the CPU (DEV=cpu) or GPU.
# usage: julia readout64.jl <state.jld2> <hz>
include(joinpath(@__DIR__, "..", "ruby_fast.jl"))
using LinearAlgebra; BLAS.set_num_threads(Threads.nthreads())
const GPU = get(ENV, "DEV", "cpu") == "gpu"
arr(T) = GPU ? CuArray{T} : Vector{T}
t, s = load_state(ARGS[1]); hz = parse(Float64, ARGS[2]); msgs = JLD2.load(ARGS[1])
function build(T)
    b = adapt(arr(T))(BeliefPropagationCache(t)); dt = datatype(b)
    for (e, m) in zip(msgs["msg_edges"], msgs["msg_tensors"]); setmessage!(b, e, adapt(dt)(m)); end
    return b
end
for T in (Float32, Float64)
    b = build(T); tt = @elapsed e, m = energy(b, s, 1.0, 1.0, 1.0, hz)
    println("$T readout, saved messages: e = ", real(e), "  m = ", real(m), "  ($(round(tt; digits=1)) s)"); flush(stdout)
    if T == Float64
        for it in 1:parse(Int, get(ENV, "NBP", "3"))
            b, d = TNQS_._update(b; maxiter = 5, tolerance = 1e-14); rescale!(b)
            e, m = energy(b, s, 1.0, 1.0, 1.0, hz)
            println("Float64 after $(5it) more BP sweeps (", d, "): e = ", real(e), "  m = ", real(m)); flush(stdout)
        end
    end
end
