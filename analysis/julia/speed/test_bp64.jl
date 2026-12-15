# Do the Float32 GPU BP messages matter for the readout? Float64 readout with the Float32 messages, then after
# Float64 BP sweeps (whole cache promoted to Float64 on the GPU).
using cuTENSOR
include(joinpath(@__DIR__, "..", "ruby_fast.jl")); include(joinpath(@__DIR__, "energy64.jl"))
t, s = load_state(ARGS[1]); hz = parse(Float64, ARGS[2])
b = adapt(CuArray{Float32})(BeliefPropagationCache(t)); b = TNQS_.update(b); rescale!(b)
for it in 1:parse(Int, get(ENV, "NBP", "60")); global b, d = TNQS_._update(b; maxiter = 5, tolerance = 1e-9); rescale!(b); end
for R in (0, 1, 2, 3, 5)
    tt = @elapsed r = energy64(b, s, 1.0, 1.0, 1.0, hz; rounds = R); println("energy64 rounds = $R: e = ", r[1], "  m = ", r[2], "  rounds: ", r[3].es, "  ($(round(tt; digits = 1)) s)"); flush(stdout)
end
b64 = adapt(CuArray{Float64})(b)
for it in 1:parse(Int, get(ENV, "NBP64", "6"))
    global b64, d = TNQS_._update(b64; maxiter = 5, tolerance = 1e-14); rescale!(b64)
    r = energy(b64, s, 1.0, 1.0, 1.0, hz); println("library: after $(5it) Float64 BP sweeps (", d, "): e = ", real(r[1]), "  m = ", real(r[2])); flush(stdout)
end
