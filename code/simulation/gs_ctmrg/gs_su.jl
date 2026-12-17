# Pure-state ground states of the ruby Heisenberg model (J_t = J_h = J_d = 1) in a field h, in the six-triangle cell,
# by imaginary-time simple update (TNQS-main apply_gates, first-order Trotter, decreasing τ).
# usage: julia gs_su.jl <h> <seed: sym | kekule | stag | c3> <D> [<init state file>]
#   sym    : product state, every triangle in the same (random, fixed) state: no pattern seeded
#   kekule : pinned first (β = 5) with bonds (1,2),(3,4),(5,6) at J = 1.5 and the others at 0.5: the columnar
#            (√3×√3, "benzene") simplex/dimer crystal of the honeycomb
#   stag   : pinned with the n_s bonds (1,4),(5,6),(2,3) strong: the staggered (parallel) dimer crystal
#   c3     : pinned with a field h ± 0.5 on the up (odd) / down (even) triangles (C6 → C3)
#   p4     : (RUBY_CELL=8) pinned with h + 1 on two of the eight triangles (1 and 7, not adjacent), h − 1/3 on the others
#   rnd    : pinned with random fields h ± 0.5 on every triangle
# RUBY_CELL=8 uses the eight-triangle (2×2 supercell) cell; its files are tagged _c8.
include("ruby_cell.jl")
using Serialization, Printf
const OUT = "/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/gs_ctmrg"
h, seed, D = parse(Float64, ARGS[1]), ARGS[2], parse(Int, ARGS[3])
Random.seed!(1234)
g = ruby_cell_graph()
if length(ARGS) >= 4
    ψ, s = deserialize(ARGS[4])
else
    s = ruby_siteinds(g)
    plus = kron([1, 1], [1, 1], [1, 1]) / sqrt(8)
    uniform = normalize(randn(Random.Xoshiro(7), 8))
    ψ = product_state(g, s, v -> seed == "sym" ? uniform : normalize(plus + 0.05 * randn(8)))
end
strong = seed == "kekule" ? [(1, 2), (3, 4), (5, 6)] : seed == "stag" ? [(1, 4), (5, 6), (2, 3)] : Tuple{Int, Int}[]
isstrong(e) = (src(e)[1], dst(e)[1]) in strong || (dst(e)[1], src(e)[1]) in strong
Jpin = isempty(strong) ? (e -> 1.0) : (e -> isstrong(e) ? 1.5 : 0.5)
rfield = Dict(v => h + 0.5 * (2 * rand() - 1) for v in vertices(g))
hpin = seed == "c3" ? (v -> isodd(v[1]) ? h + 0.5 : h - 0.5) :
    seed == "p4" ? (v -> v[1] in (1, 7) ? h + 1.0 : h - 1 / 3) :
    seed == "rnd" ? (v -> rfield[v]) : (v -> h)

bpc = BeliefPropagationCache(ψ)
kw = (; maxdim = D, cutoff = 1e-14)
function evolve(bpc, τ, nmax; Jb = e -> 1.0, hv = v -> h, check = 25, tol = 1e-9, label = "")
    gates = su_gates(g, s, h, τ; Jb, hv)
    E_old = Inf
    for n in 1:nmax
        bpc, _ = apply_gates(gates, bpc; apply_kwargs = kw, update_cache = false)
        if n % check == 0 || n == nmax
            b = bp_cache(network(bpc))
            E = bp_energy(b, g, s, h)
            @printf("%s τ = %.3f step %4d: E_BP = %.10f  m = %.6f  D = %d\n", label, τ, n, E, bp_magnetization(b, g, s), TensorNetworkQuantumSimulator.maxvirtualdim(network(bpc)))
            flush(stdout)
            abs(E - E_old) < tol * check && break
            E_old = E
        end
    end
    return bpc
end
t0 = time()
if seed != "sym" && length(ARGS) < 4
    for τ in (0.1, 0.05)
        global bpc = evolve(bpc, τ, 50; Jb = Jpin, hv = hpin, tol = 0.0, label = "pin")
    end
end
for (τ, nmax) in ((0.1, 300), (0.05, 400), (0.02, 600), (0.01, 800), (0.005, 800))
    global bpc = evolve(bpc, τ, nmax; label = "SU")
end
b = bp_cache(network(bpc))
E = bp_energy(b, g, s, h)
@printf("final: h = %.3f seed = %s D = %d E_BP = %.10f m = %.6f (%.1f min)\n", h, seed, D, E, bp_magnetization(b, g, s), (time() - t0) / 60)
serialize(joinpath(OUT, "state_h$(h)_$(seed)_D$(D)$(CELL_NAME == "6" ? "" : "_c" * CELL_NAME).jls"), (network(b), s))
