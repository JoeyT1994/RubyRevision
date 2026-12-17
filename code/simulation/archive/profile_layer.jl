# Stage-by-stage timing of one cooling layer (local GPU). usage: julia profile_layer.jl <chi> <Float32|Float64>
include("ruby_resume_lib.jl")
const TNQS_ = TensorNetworkQuantumSimulator
R = "/mnt/home/jtindall/ceph/Data/RubyLattice"
chi = parse(Int, ARGS[1]); T = ARGS[2] == "Float32" ? Float32 : Float64
hz = 2.25
t, s = load_state("$R/ThermalStatesFullDiagram/h$(hz)Chi$(chi)Beta200.0.jld2")
t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{T})(t_bpc); dtype = datatype(t_bpc)
t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
dτ = 0.002; Jt = Jd = Jh = 1.0; v1, v2 = (1,1), (3,1)
ssg = [adapt(dtype)(real(ITensors.op("Rz", s[v][k]; θ = -im*hz*dτ))) for v in (v1, v2) for k in 1:3]
ivg = ITensor[]
for v in (v1, v2), (a, b) in ((1,2), (2,3), (3,1))
    push!(ivg, adapt(dtype)(real(ITensors.op("Rxxyyzz", s[v][a], s[v][b]; θ = -0.5*im*Jt*dτ))))
end
bg = [adapt(dtype)(f(s, Jt, Jh, Jd, 2*dτ)) for f in (se_nw_gate, sw_ne_gate, n_s_gate)]
kw = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)
timers = Dict{String,Float64}()
tick(name, f) = (CUDA.synchronize(); t0 = time(); r = f(); CUDA.synchronize(); timers[name] = get(timers, name, 0.0) + time() - t0; r)
function layer!(i)
    tick("single-site gates (6)", () -> for (k, g) in enumerate(ssg); apply_gate_iTNS!(g, t_bpc, k <= 3 ? [v1] : [v2], dtype; kw...); end)
    tick("intra-triangle gates (6)", () -> for (k, g) in enumerate(ivg); apply_gate_iTNS!(g, t_bpc, k <= 3 ? [v1] : [v2], dtype; kw...); end)
    tick("bond gates (3)", () -> for (g, vm) in zip(bg, ((2,1), (2,2), (2,3))); global t_bpc = apply_gate_iTNS!(g, t_bpc, [v1, vm, v2], dtype; kw...); end)
    if i % 2 == 0
        global t_bpc = tick("BP update", () -> TNQS_.update(t_bpc))
        tick("partitionfunction", () -> log(partitionfunction(t_bpc)))
        tick("rescale!", () -> rescale!(t_bpc))
    end
    if i % 10 == 0
        tick("energy measurement", () -> energy(t_bpc, s, Jt, Jh, Jd, hz))
        tick("loop weight", () -> loop_weight(t_bpc, s))
    end
end
for i in 1:10; layer!(i); end            # warm-up / compilation
empty!(timers)
n = 20; t0 = time()
for i in 1:n; layer!(i); end
tot = time() - t0
println("chi=$chi $T: $(round(tot/n; digits=3)) s per layer (incl. measurement every 10 layers)")
for (k, v) in sort(collect(timers), by = x -> -x[2]); println("  ", rpad(k, 28), round(v/n; digits=4), " s/layer  (", round(100v/tot; digits=1), "%)"); end
# BP iterations needed after one layer of gates
t2 = copy(t_bpc)
for (g, vm) in zip(bg, ((2,1), (2,2), (2,3))); global t2 = apply_gate_iTNS!(g, t2, [v1, vm, v2], dtype; kw...); end
_, diffs, conv, iters = TNQS_._update(t2)
println("  BP sweeps to converge after one layer: $iters (converged=$conv)")
