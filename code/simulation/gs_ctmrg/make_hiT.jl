# High-temperature purified states with the production cooling step of ../fresh.jl / ../ruby_fast.jl (second order,
# exact triangle gates), on the CPU in Float64, saved in the ThermalStates JLD2 format for export_thermal.jl.
# Prints the double-layer BP energy (energy() of ruby_functions.jl) along the way.
# Run in the Research environment: julia --project=~/.julia/dev/TensorNetworkQuantumSimulatorResearch make_hiT.jl <chi> <dτ> <β1,β2,...>
cd("/mnt/home/jtindall/Documents/Ruby/code/simulation")
include("/mnt/home/jtindall/Documents/Ruby/code/simulation/ruby_fast.jl")
const OUT = "/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/gs_ctmrg/thermal"
chi, dτ, βs = parse(Int, ARGS[1]), parse(Float64, ARGS[2]), parse.(Float64, split(ARGS[3], ","))
hz = 0.0
v1, v2, vms = (1, 1), (3, 1), ((2, 1), (2, 2), (2, 3))
g = unit_cell(3); vs = collect(vertices(g))
s = Dictionary(vs, [v ∉ vms ? [Index(2, "S=1/2") for _ in 1:6] : Index[] for v in vs])
ts = Dictionary(vs, [v ∉ vms ? ITensors.delta(s[v][1], s[v][4]) * ITensors.delta(s[v][2], s[v][5]) * ITensors.delta(s[v][3], s[v][6]) : ITensor(1.0) for v in vs])
t = TensorNetworkState(TensorNetwork(ts, g)); TNQS_.insert_virtualinds!(t; bond_dimension = 1)
t_bpc = TNQS_.update(BeliefPropagationCache(t)); rescale!(t_bpc); dtype = datatype(t_bpc)
Jt = Jd = Jh = 1.0
V = Dict(v => vertex_gate(s[v], Jt, hz, dτ) for v in (v1, v2))
B = [f(s, Jt, Jh, Jd, 2 * dτ) for f in (se_nw_gate, sw_ne_gate, n_s_gate)]
B3x2 = n_s_gate(s, Jt, Jh, Jd, 4 * dτ)
kw = (; maxdim = chi, cutoff = 1e-14, normalize_tensors = false)
β = 0.0
for target in βs
    while β < target - 1e-9
        for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
        global t_bpc = apply_gate_iTNS!(B[1], t_bpc, [v1, vms[1], v2], dtype; kw...)
        global t_bpc = apply_gate_iTNS!(B[2], t_bpc, [v1, vms[2], v2], dtype; kw...)
        global t_bpc = apply_gate_iTNS!(B3x2, t_bpc, [v1, vms[3], v2], dtype; kw...)
        global t_bpc = apply_gate_iTNS!(B[2], t_bpc, [v1, vms[2], v2], dtype; kw...)
        global t_bpc = apply_gate_iTNS!(B[1], t_bpc, [v1, vms[1], v2], dtype; kw...)
        for v in (v1, v2); apply_gate_iTNS!(V[v], t_bpc, [v], dtype; kw...); end
        global t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
        global β += 4dτ
        if abs(β - round(β; digits = 1)) < 1e-9 && round(β; digits = 1) * 10 % 5 == 0
            e, _ = energy(t_bpc, s, Jt, Jh, Jd, hz)
            println("beta = $(round(β; digits = 3)) E_BP(double) = $(real(e)) D = $(maxvirtualdim(t_bpc))"); flush(stdout)
        end
    end
    JLD2.save(joinpath(OUT, "hiT_h0.0Chi$(chi)Beta$(target).jld2"), Dict("density_matrix" => network(t_bpc), "sinds" => s))
    println("saved beta = $target"); flush(stdout)
end
