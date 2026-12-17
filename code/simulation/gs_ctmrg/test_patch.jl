# Validation (b): iCTMRG on states of the ruby cell. (1) a product state: iCTMRG = BP = exact; (2) a weakly
# entangled state (short imaginary time evolution, D = 2, 3): iCTMRG vs BP, and vs the finite CTMRGCache in the bulk
# of a finite brick-wall patch built from the same tensors.
include("ruby_cell.jl")
using Printf
using TensorNetworkQuantumSimulator: CTMRGCache, norm_factors, virtualinds, NamedGraph
using ITensors: dim
Random.seed!(11)
g = ruby_cell_graph(); s = ruby_siteinds(g); h = 0.3

# (1) product state, a different random triangle state per vertex
ψ0 = product_state(g, s, v -> normalize(randn(ComplexF64, 8)))
bpc = bp_cache(ψ0)
c = update(ICTMRGCache(ψ0, ruby_cell(), 4; bond = brickwall); tolerance = 1e-12, maxiter = 20)
@printf("product state: E_BP = %.14f  E_iCTMRG = %.14f  diff = %.1e\n", bp_energy(bpc, g, s, h), ctm_energy(c, g, s, h)[1], abs(bp_energy(bpc, g, s, h) - ctm_energy(c, g, s, h)[1]))

# (2) weakly entangled: SU from the product state for β = 0.3 at D = 2 and 3
for D in (3,)
    bpc = BeliefPropagationCache(ψ0)
    for n in 1:15
        bpc, _ = apply_gates(su_gates(g, s, h, 0.02), bpc; apply_kwargs = (; maxdim = D, cutoff = 1e-14), update_cache = false)
    end
    bpc = bp_cache(network(bpc)); ψ = network(bpc)
    Ebp = bp_energy(bpc, g, s, h)
    for χ in (4, 8, 16, 32)
        c = update(ICTMRGCache(ψ, ruby_cell(), χ; bond = brickwall); tolerance = 1e-11, maxiter = 200)
        E, spread, _ = ctm_energy(c, g, s, h)
        @printf("D = %d χ = %2d: E_BP = %.12f  E_iCTMRG = %.12f  (spread over the two copies of each term %.1e)\n", D, χ, Ebp, E, spread)
    end
    # finite brick-wall patch, Nx × Ny, tensors from the cell; dangling legs closed with a fixed random vector
  for (Nx, Ny) in ((14, 8), (20, 12), (26, 16))
    cell = ruby_cell()
    c = ICTMRGCache(ψ, cell, 1; bond = brickwall)       # just for the leg layout
    P = NamedGraph([(x, y) for x in 1:Nx for y in 1:Ny])
    for x in 1:Nx, y in 1:Ny
        x < Nx && add_edge!(P, NamedEdge((x, y) => (x + 1, y)))
        y < Ny && brickwall(x, y, NORTH) && add_edge!(P, NamedEdge((x, y) => (x, y + 1)))
    end
    link = Dict{Any, Index}()
    for e in edges(P)
        link[(src(e), dst(e))] = link[(dst(e), src(e))] = Index(D, "Link")
    end
    rng = Random.Xoshiro(3)
    closing = Dict{Any, Vector{ComplexF64}}()
    ts = Dictionary{Tuple{Int, Int}, ITensor}(); sp = Dictionary{Tuple{Int, Int}, Vector{Index}}()
    for x in 1:Nx, y in 1:Ny
        cx, cy = mod1(x, 6), mod1(y, 2)
        v = cell[cx, cy]
        t = ψ[v]
        sv = [Index(2, "S=1/2,n=$k") for k in 1:3]
        t = replaceinds(t, s[v], sv)
        for d in 1:4
            l = c.legs[(cx, cy, d)]
            isempty(l) && continue
            nb = (x + TensorNetworkQuantumSimulator.STEPS[d][1], y + TensorNetworkQuantumSimulator.STEPS[d][2])
            if haskey(link, ((x, y), nb))
                t = replaceinds(t, l, [link[((x, y), nb)]])
            else
                vec = get!(() -> normalize(randn(rng, ComplexF64, dim(only(l)))), closing, only(l))
                t = t * ITensor(vec, only(l))
            end
        end
        set!(ts, (x, y), t); set!(sp, (x, y), sv)
    end
    Ψ = TensorNetworkState(TensorNetwork(ts, P))
    fc = update(CTMRGCache(Ψ, 32); maxiter = 60)
    # bulk energy: the triangles and bonds of the central 6 × 2 block, x ∈ 5:10, y ∈ 4:5
    Ebulk = 0.0
    x0, y0 = Nx ÷ 2 - 2, Ny ÷ 2   # a 6 × 2 block at the centre
    for x in x0:(x0 + 5), y in y0:(y0 + 1)
        v = cell[mod1(x, 6), mod1(y, 2)]
        Ebulk += expect_rdm(reduced_density_matrix(fc, [(x, y)]), triangle_ham(sp[(x, y)], h))
        for (d, nb) in ((EAST, (x + 1, y)), (NORTH, (x, y + 1)))
            has_edge(P, (x, y), nb) || continue
            w = cell[mod1(nb[1], 6), mod1(nb[2], 2)]
            pu, pw = BOND_SPINS[(v, w)]
            H = sum(op("sisj", a, b) * op("I", sp[(x, y)][pu][3 - i]) * op("I", sp[nb][pw][3 - j]) for (i, a) in enumerate(sp[(x, y)][pu]) for (j, b) in enumerate(sp[nb][pw]))
            Ebulk += expect_rdm(reduced_density_matrix(fc, [(x, y), nb]), H)
        end
    end
    @printf("D = %d finite %d×%d patch, CTMRGCache χ = 32, central 6×2 block (x ≥ %d, y ≥ %d): E = %.12f\n", D, Nx, Ny, x0, y0, Ebulk / 2 / 18)
    flush(stdout)
  end
end
