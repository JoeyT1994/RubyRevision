# The six-triangle unit cell of the ruby lattice (the six triangles around a hexagon), its brick-wall
# drawing for ICTMRGCache, and the Hamiltonian H = Σ_triangles [Σ S_i·S_j + h Σ S^z_i] + Σ_bonds
# (S_a + S_b)·(S_c + S_d), J_t = J_h = J_d = 1, with the conventions of ../six_site_functions.jl.
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: ICTMRGCache, brickwall, site_rdm, bond_rdm, update, EAST, NORTH, normalize_rdm
using ITensors: ITensors, ITensor, Index, op, @OpName_str, @SiteType_str, inds, dag, prime, noprime, scalar, replaceinds
using NamedGraphs: NamedGraph, NamedEdge, src, dst
using Graphs: add_edge!, add_vertex!, has_edge
using Dictionaries: Dictionary

function ITensors.op(::OpName"sisj", ::SiteType"S=1/2", s1::Index, s2::Index)
    return 1 / 4 * (op("X", s1) * op("X", s2) + op("Y", s1) * op("Y", s2) + op("Z", s1) * op("Z", s2))
end

# honeycomb vertices (i, 1), i = 1..6 around the hexagon; edges: the ring and the three chords (i, i+3)
function ruby_cell_graph()
    g = NamedGraph([(i, 1) for i in 1:6])
    for i in 1:6
        add_edge!(g, NamedEdge((i, 1) => (mod1(i + 1, 6), 1)))
    end
    for i in 1:3
        add_edge!(g, NamedEdge((i, 1) => (i + 3, 1)))
    end
    return g
end

# Which two spins of each triangle a bond couples (six_site_functions.jl): n_s bonds use spins 2,3 at both
# ends; ne_sw and nw_se bonds spins 1,3 at their source and 1,2 at their destination.
const N_S = [(1, 4), (5, 6), (2, 3)]
const NE_SW = [(2, 5), (6, 1), (4, 3)]
const NW_SE = [(5, 4), (1, 2), (3, 6)]
function bond_spins()
    pairs = Dict{Tuple{Tuple{Int, Int}, Tuple{Int, Int}}, Tuple{Vector{Int}, Vector{Int}}}()
    for (a, b) in N_S
        pairs[((a, 1), (b, 1))] = ([2, 3], [2, 3])
    end
    for (a, b) in [NE_SW; NW_SE]
        pairs[((a, 1), (b, 1))] = ([1, 3], [1, 2])
    end
    # both orientations
    for ((u, w), (pu, pw)) in collect(pairs)
        pairs[(w, u)] = (pw, pu)
    end
    return pairs
end
const BOND_SPINS = bond_spins()

# The brick-wall drawing: rows [1 2 5 4 3 6] and [4 3 6 1 2 5], vertical bonds above x + y even.
ruby_cell() = [(v, 1) for v in [1 4; 2 3; 5 6; 4 1; 3 2; 6 5]]

# Triangle Hamiltonian (with the field) on the three site indices of a vertex
function triangle_ham(sv, h)
    a, b, c = sv
    H = op("sisj", a, b) * op("I", c) + op("sisj", b, c) * op("I", a) + op("sisj", a, c) * op("I", b)
    H += h * 0.5 * (op("Z", a) * op("I", b) * op("I", c) + op("I", a) * op("Z", b) * op("I", c) + op("I", a) * op("I", b) * op("Z", c))
    return H
end

# Bond Hamiltonian between two triangles (4 couplings), J scales it
function bond_ham(s, u, w; J = 1.0)
    pu, pw = BOND_SPINS[(u, w)]
    su, sw = s[u][pu], s[w][pw]
    H = ITensor()
    for (i, a) in enumerate(su), (j, b) in enumerate(sw)
        t = op("sisj", a, b) * op("I", su[3 - i]) * op("I", sw[3 - j])
        H = isempty(inds(H)) ? t : H + t
    end
    return J * H
end

# ⟨O⟩ from an rdm ρ(s, s') normalised to trace one: tr(ρ O), O(s', s)
# (identity on the rdm's other sites)
function expect_rdm(ρ, O)
    rest = [i for i in inds(ρ; plev = 0) if !(i in inds(O))]
    for i in rest
        O = O * op("I", i)
    end
    return real(scalar(ρ * O))
end

using TensorNetworkQuantumSimulator: BeliefPropagationCache, TensorNetworkState, apply_gates, reduced_density_matrix, network
using ITensors: onehot, normalize
using NamedGraphs: edges, vertices, neighbors
using Dictionaries: set!
using Random
using LinearAlgebra: eigen, Hermitian

ruby_siteinds(g) = Dictionary(collect(vertices(g)), [[Index(2, "S=1/2,n=$k") for k in 1:3] for v in vertices(g)])

# A product state: each triangle in the state `psi(v)` (a length-8 vector on its spins 1,2,3), with
# bonds of dimension one.
function product_state(g, s, psi)
    l = Dict{NamedEdge, Index}()
    for e in edges(g)
        l[e] = Index(1, "Link"); l[reverse(e)] = l[e]
    end
    ts = Dictionary{eltype(vertices(g)), ITensor}()
    for v in vertices(g)
        t = ITensor(reshape(ComplexF64.(psi(v)), 2, 2, 2), s[v]...)
        for u in neighbors(g, v)
            t = t * onehot(l[NamedEdge(v => u)] => 1)
        end
        set!(ts, v, t)
    end
    return TensorNetworkState(TensorNetwork(ts, g))
end
using TensorNetworkQuantumSimulator: TensorNetwork

# Hamiltonian terms: per triangle (with the field `hv(v)`) and per bond (scaled by `Jb(e)`)
triangle_terms(g, s, h; hv = v -> h) = Dict(v => triangle_ham(s[v], hv(v)) for v in vertices(g))
bond_terms(g, s; Jb = e -> 1.0) = Dict((src(e), dst(e)) => bond_ham(s, src(e), dst(e); J = Jb(e)) for e in edges(g))

# One first-order Trotter step of simple update: triangles, then bonds in the three bond classes.
function su_gates(g, s, h, τ; hv = v -> h, Jb = e -> 1.0)
    gates = ITensor[]
    for (v, H) in triangle_terms(g, s, h; hv)
        push!(gates, ITensors.exp(-τ * H))
    end
    for (e, H) in bond_terms(g, s; Jb)
        push!(gates, ITensors.exp(-τ * H))
    end
    return gates
end

# Energy per spin from BP (rdms of triangles and bonds) on the unit-cell graph.
function bp_energy(bpc, g, s, h)
    E = 0.0
    for (v, H) in triangle_terms(g, s, h)
        E += expect_rdm(reduced_density_matrix(bpc, [v]), H)
    end
    for ((u, w), H) in bond_terms(g, s)
        E += expect_rdm(reduced_density_matrix(bpc, [u, w]), H)
    end
    return E / 18
end
function bp_magnetization(bpc, g, s)
    return sum(expect_rdm(reduced_density_matrix(bpc, [v]), 0.5 * (op("Z", s[v][1]) * op("I", s[v][2]) * op("I", s[v][3]) +
        op("I", s[v][1]) * op("Z", s[v][2]) * op("I", s[v][3]) + op("I", s[v][1]) * op("I", s[v][2]) * op("Z", s[v][3]))) for v in vertices(g)) / 18
end

# Energy per spin from iCTMRG on the brick-wall cell: every vertex and bond appears twice in the 6 × 2 cell.
function ctm_energy(c, g, s, h)
    tri, bnd = triangle_terms(g, s, h), bond_terms(g, s)
    cell = c.cell
    Lx, Ly = size(cell)
    terms = Dict{Any, Vector{Float64}}()
    for x in 1:Lx, y in 1:Ly
        v = cell[x, y]
        push!(get!(terms, v, Float64[]), expect_rdm(site_rdm(c, (x, y)), tri[v]))
        for d in (EAST, NORTH)
            isempty(c.legs[(x, y, d)]) && continue
            w = cell[TensorNetworkQuantumSimulator.shift(c, (x, y), d)...]
            push!(get!(terms, (v, w), Float64[]), expect_rdm(bond_rdm(c, (x, y), d), bnd[haskey(bnd, (v, w)) ? (v, w) : (w, v)]))
        end
    end
    # each term from its two positions: the mean, and the spread as a check of convergence
    E = sum(mean(t) for t in values(terms)) / 18
    spread = maximum(maximum(t) - minimum(t) for t in values(terms))
    return E, spread, terms
end
using Statistics: mean

# A converged BP cache of the state, and its BP energy.
function bp_cache(ψ)
    bpc = update(BeliefPropagationCache(ψ); maxiter = 200, tolerance = 1e-13)
    return bpc
end
