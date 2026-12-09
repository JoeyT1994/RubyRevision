# Compare the standard and fast bond updates: (1) cool D = 64 from β = 0 to β = 4, (2) 10 steps from a D = 96 state at β = 100.
using cuTENSOR
include(joinpath(@__DIR__, "..", "ruby_fast.jl"))
include(joinpath(@__DIR__, "fast_lib.jl"))
println("cuTENSOR ext: ", Base.get_extension(ITensors.NDTensors, :NDTensorscuTENSORExt) !== nothing); flush(stdout)
const R = "/mnt/home/jtindall/ceph/Data/RubyLattice/ThermalStatesFullDiagram"
v1, v2, vms = (1,1), (3,1), ((2,1), (2,2), (2,3)); Jt = Jd = Jh = 1.0; hz = 0.0; dτ = 0.01
function fresh_state()
    g = unit_cell(3); vs = collect(vertices(g))
    s = Dictionary(vs, [v ∉ vms ? [Index(2, "S=1/2") for _ in 1:6] : Index[] for v in vs])
    ts = Dictionary(vs, [v ∉ vms ? ITensors.delta(s[v][1], s[v][4]) * ITensors.delta(s[v][2], s[v][5]) * ITensors.delta(s[v][3], s[v][6]) : ITensor(1.0) for v in vs])
    t = TensorNetworkState(TensorNetwork(ts, g)); TNQS_.insert_virtualinds!(t; bond_dimension = 1)
    return t, s
end
function run(t, s, chi, nsteps, fast; every = 10)
    t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{Float32})(t_bpc); dtype = datatype(t_bpc)
    t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
    V = Dict(v => adapt(dtype)(vertex_gate(s[v], Jt, hz, dτ)) for v in (v1, v2))
    B = [adapt(dtype)(f(s, Jt, Jh, Jd, 2*dτ)) for f in (se_nw_gate, sw_ne_gate, n_s_gate)]
    B3x2 = adapt(dtype)(n_s_gate(s, Jt, Jh, Jd, 4*dτ))
    kw = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)
    ag! = fast ? apply_gate_iTNS_fast! : apply_gate_iTNS!
    es = Float64[]; tt = 0.0
    for i in 1:nsteps
        CUDA.synchronize(); t0 = time()
        for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
        t_bpc = ag!(B[1], t_bpc, [v1, vms[1], v2], dtype; kw...)
        t_bpc = ag!(B[2], t_bpc, [v1, vms[2], v2], dtype; kw...)
        t_bpc = ag!(B3x2, t_bpc, [v1, vms[3], v2], dtype; kw...)
        t_bpc = ag!(B[2], t_bpc, [v1, vms[2], v2], dtype; kw...)
        t_bpc = ag!(B[1], t_bpc, [v1, vms[1], v2], dtype; kw...)
        for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
        t_bpc = bp_update(t_bpc); rescale!(t_bpc)
        CUDA.synchronize(); i > 1 && (tt += time() - t0)
        i % every == 0 && push!(es, real(first(energy(t_bpc, s, Jt, Jh, Jd, hz))))
    end
    return es, tt / (nsteps - 1), maxvirtualdim(t_bpc)
end
t, s = fresh_state()
for fast in (false, true)
    es, ts, d = run(deepcopy(t), s, 64, 100, fast)
    println(fast ? "fast " : "std  ", " beta 0->4, D=64 (reached $d): step $(round(ts; digits=3)) s, e = ", round.(es; digits=8)); flush(stdout)
end
t, s = load_state("$R/h0.0Chi96Beta100.0.jld2")
for fast in (false, true)
    es, ts, d = run(deepcopy(t), s, 96, 10, fast; every = 2)
    println(fast ? "fast " : "std  ", " beta 100->100.4, D=96: step $(round(ts; digits=3)) s, e = ", round.(es; digits=8)); flush(stdout)
end
