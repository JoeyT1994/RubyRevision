# energy64 against energy: (i) run's Float32 GPU readout, (ii) hybrid Float64 readout from the same Float32 cache,
# (iii) library energy with the whole cache promoted to Float64 on the CPU (reference for (ii)).
get(ENV, "USE_CT", "1") == "1" && @eval using cuTENSOR
include(joinpath(@__DIR__, "..", "ruby_fast.jl")); include(joinpath(@__DIR__, "energy64.jl"))
t, s = load_state(ARGS[1]); hz = parse(Float64, ARGS[2]); msgs = JLD2.load(ARGS[1])
b = adapt(CuArray{Float32})(BeliefPropagationCache(t)); dt = datatype(b)
if haskey(msgs, "msg_edges")
    for (e, m) in zip(msgs["msg_edges"], msgs["msg_tensors"]); setmessage!(b, e, adapt(dt)(m)); end
else
    b = TNQS_.update(b); rescale!(b)
    for it in 1:parse(Int, get(ENV, "NBP", "20")); global b, d = TNQS_._update(b; maxiter = 5, tolerance = 1e-9); rescale!(b); end
end
tt = @elapsed r = energy(b, s, 1.0, 1.0, 1.0, hz);   println("Float32 GPU readout : e = ", real(r[1]), "  m = ", real(r[2]), "  ($(round(tt; digits=1)) s)")
for k in 1:2
    tt = @elapsed r = energy64(b, s, 1.0, 1.0, 1.0, hz); println("Float64 readout     : e = ", real(r[1]), "  m = ", real(r[2]), "  rounds ", r[3].es, "  ($(round(tt; digits=1)) s)")
end
if get(ENV, "CPU32", "0") == "1"
    tt = @elapsed r = energy(adapt(Vector{Float32})(b), s, 1.0, 1.0, 1.0, hz); println("Float32 CPU library : e = ", real(r[1]), "  m = ", real(r[2]), "  ($(round(tt; digits=1)) s)")
end
if get(ENV, "REF", "1") == "1"
    tt = @elapsed r = energy(adapt(Vector{Float64})(b), s, 1.0, 1.0, 1.0, hz); println("Float64 CPU library : e = ", real(r[1]), "  m = ", real(r[2]), "  ($(round(tt; digits=1)) s)")
end
