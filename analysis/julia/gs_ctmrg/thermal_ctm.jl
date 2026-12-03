# BP vs iCTMRG energies of the two-site thermal states (purified ρ^{1/2}(β), exported by export_thermal.jl).
#
# usage: julia thermal_ctm.jl <state.npz> flat <χ1,χ2,...> [maxiter = 30] [projector = half]
#   flat   : Z = Tr ρ^{1/2}(β) = Z(β/2), each tensor's physical legs traced with its ancillas (bonds D): energy at
#            β/2, ⟨H⟩ = Tr(H ρ^{1/2}) / Tr ρ^{1/2}. H is real symmetric, so which of the physical / ancilla legs H acts
#            on from the left is immaterial.
# The two-site cell A, B (bond k = 1 se_nw, 2 sw_ne, 3 n_s, conventions of ruby_functions.jl) is drawn as a 4 × 2
# brick wall (eight distinct vertices, so the cell graph has no double edges): vertical bonds are n_s, the bond to
# the east of an A triangle (x + y even) se_nw, to its west sw_ne. h = 0, J_t = J_h = J_d = 1.
include("ruby_cell.jl")
using TensorNetworkQuantumSimulator: TensorNetwork, contract_site, contract_bond, incoming_messages, maxvirtualdim
using ITensors: delta, array, dim, scalar
using NPZ, Printf, Serialization

# the spins each bond class couples, (A side, B side): from se_nw_gate, sw_ne_gate, n_s_gate
const PAIRS = Dict(1 => ([2, 3], [1, 2]), 2 => ([1, 2], [1, 3]), 3 => ([1, 3], [2, 3]))
# The brick cell: "4x2" (eight distinct triangles) or "6x2" (the six-triangle √3×√3 cell of ruby_cell.jl, each
# triangle twice). Set THERMAL_CELL; default 6x2. A triangles sit at x + y even.
const CELLNAME = get(ENV, "THERMAL_CELL", "6x2")
const LABELS = CELLNAME == "4x2" ? reshape(collect(1:8), 4, 2) : [1 4; 2 3; 5 6; 4 1; 3 2; 6 5]
const Lx, Ly = size(LABELS)
const POS = [(x, y) for x in 1:Lx, y in 1:Ly]
vert(p) = (LABELS[p...], 1)
isA(v) = (p = first(q for q in POS if vert(q) == v); iseven(p[1] + p[2]))
const VS = sort(unique(vec(vert.(POS))))
east(p) = (mod1(p[1] + 1, Lx), p[2])
north(p) = (p[1], mod1(p[2] + 1, Ly))

# the cell graph and the class of each of its edges
function thermal_cell()
    g = NamedGraph(VS)
    class = Dict{Tuple{Tuple{Int, Int}, Tuple{Int, Int}}, Int}()
    for p in POS
        v = vert(p)
        bonds = [(vert(east(p)), iseven(p[1] + p[2]) ? 1 : 2)]
        brickwall(p..., NORTH) && push!(bonds, (vert(north(p)), 3))
        for (w, k) in bonds
            if haskey(class, (v, w))
                @assert class[(v, w)] == k
                continue
            end
            add_edge!(g, NamedEdge(v => w))
            class[(v, w)] = class[(w, v)] = k
        end
    end
    @assert all(v -> length(neighbors(g, v)) == 3, vertices(g))
    return g, class
end

# the A or B array on fresh site indices and the cell's bond indices
function build(file, route)
    d = npzread(file)
    arrays = Dict(true => Float64.(d["A"]), false => Float64.(d["B"]))
    D = size(arrays[true], 7)
    g, class = thermal_cell()
    link = Dict{Any, Index}()
    for e in edges(g)
        link[(src(e), dst(e))] = link[(dst(e), src(e))] = Index(D, "Link")
    end
    legs(v) = [link[(v, only(u for u in neighbors(g, v) if class[(v, u)] == k))] for k in 1:3]
    s = Dictionary(VS, [[Index(2, "S=1/2,n=$k") for k in 1:6] for v in VS])
    ts = Dictionary{Tuple{Int, Int}, ITensor}()
    for v in VS
        a = arrays[isA(v)]
        # trace physical k with ancilla k + 3
        f = zeros(D, D, D)
        for i in 1:2, j in 1:2, k in 1:2
            f .+= a[i, j, k, i, j, k, :, :, :]
        end
        set!(ts, v, ITensor(f, legs(v)...))
    end
    tn = TensorNetwork(ts, g)
    return tn, arrays, s, g, class, legs, D
end

# ---- operators ----
const SX = [0 0.5; 0.5 0]
const SZ = [0.5 0; 0 -0.5]
const ISY = [0 0.5; -0.5 0]      # i S^y, real; S^y ⊗ S^y = −(i S^y) ⊗ (i S^y)
const COMPONENTS = ((SX, 1.0), (ISY, -1.0), (SZ, 1.0))

# flat route: the triangle tensor with single-spin operators ops = [(k, M), ...] inserted, Tr over each spin pair
function flat_tensor(a, ops, legs)
    D = size(a, 7)
    M = [[1.0 0.0; 0.0 1.0] for _ in 1:3]
    for (k, m) in ops
        M[k] = m
    end
    f = zeros(D, D, D)
    # Tr(O ρ) = Σ O[c, r] ρ[r, c], r physical, c ancilla
    for i in 1:2, j in 1:2, k in 1:2, ip in 1:2, jp in 1:2, kp in 1:2
        c = M[1][ip, i] * M[2][jp, j] * M[3][kp, k]
        iszero(c) || (f .+= c .* a[i, j, k, ip, jp, kp, :, :, :])
    end
    return ITensor(f, legs...)
end

# ⟨H_triangle⟩ and ⟨H_bond⟩ from a function `ratio(factors_by_vertex)` returning ⟨Π O⟩ for flat impurities
function flat_terms(arrays, legs, g, class, closed_site, closed_bond)
    terms = Dict{Any, Float64}()
    for p in POS
        v = vert(p)
        a = arrays[isA(v)]
        E = 0.0
        for (i, j) in ((1, 2), (2, 3), (1, 3)), (m, sgn) in COMPONENTS
            E += sgn * closed_site(p, flat_tensor(a, [(i, m), (j, m)], legs(v)))
        end
        terms[p] = E
        for (d, q) in ((EAST, east(p)), (NORTH, north(p)))
            brickwall(p..., d) || continue
            w = vert(q)
            k = class[(v, w)]
            pv, pw = isA(v) ? PAIRS[k] : reverse(PAIRS[k])
            E = 0.0
            for (m, sgn) in COMPONENTS
                Fv = sum(flat_tensor(a, [(i, m)], legs(v)) for i in pv)
                Fw = sum(flat_tensor(arrays[isA(w)], [(i, m)], legs(w)) for i in pw)
                E += sgn * closed_bond(p, d, Fv, Fw)
            end
            terms[(p, d)] = E
        end
    end
    return terms
end

energy_per_spin(terms) = sum(values(terms)) / (3 * length(POS))

function flat_bp(tn, arrays, legs, g, class)
    bpc = update(BeliefPropagationCache(tn); maxiter = 500, tolerance = 1e-14)
    function closed_site(p, F)
        v = vert(p)
        ms = incoming_messages(bpc, [v])
        return scalar(ITensors.contract([ms; F])) / scalar(ITensors.contract([ms; tn[v]]))
    end
    function closed_bond(p, d, Fv, Fw)
        v, w = vert(p), vert(d == EAST ? east(p) : north(p))
        ms = incoming_messages(bpc, [v, w])
        return scalar(ITensors.contract([ms; Fv; Fw])) / scalar(ITensors.contract([ms; tn[v]; tn[w]]))
    end
    return flat_terms(arrays, legs, g, class, closed_site, closed_bond)
end

function flat_ctm(c, tn, arrays, legs, g, class)
    closed_site(p, F) = scalar(contract_site(c, p, [F])) / scalar(contract_site(c, p, [tn[vert(p)]]))
    function closed_bond(p, d, Fv, Fw)
        q = d == EAST ? east(p) : north(p)
        return scalar(contract_bond(c, p, d, [Fv], [Fw])) / scalar(contract_bond(c, p, d, [tn[vert(p)]], [tn[vert(q)]]))
    end
    return flat_terms(arrays, legs, g, class, closed_site, closed_bond)
end

# ---- main ----
if abspath(PROGRAM_FILE) == @__FILE__
    file, route, χs = ARGS[1], ARGS[2], parse.(Int, split(ARGS[3], ","))
    maxiter = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 30
    projector = length(ARGS) >= 5 ? Symbol(ARGS[5]) : :half
    net, arrays, s, g, class, legs, D = build(file, route)
    tag = replace(basename(file), ".npz" => "")
    route == "flat" || error("only the flat route is implemented")
    t = @elapsed terms = flat_bp(net, arrays, legs, g, class)
    Ebp = energy_per_spin(terms)
    @printf("%s %s cell %s D = %d: E_BP = %.10f (%.1f s)\n", tag, route, CELLNAME, D, Ebp, t)
    flush(stdout)
    cell = [vert(p) for p in POS]
    for χ in χs
        tc = @elapsed begin
            c = ICTMRGCache(net, cell, χ; bond = brickwall)
            obs(c) = energy_per_spin(flat_ctm(c, net, arrays, legs, g, class))
            c = update(c; projector, observable = obs, tolerance = 1e-9, maxiter, verbose = true)
            terms = flat_ctm(c, net, arrays, legs, g, class)
        end
        E = energy_per_spin(terms)
        @printf("RESULT %s %s %s cell %s D = %d χ = %d E_BP = %.10f E_iCTMRG = %.10f diff = %.3e (%.1f s)\n", tag, route, projector, CELLNAME, D, χ, Ebp, E, Ebp - E, tc)
        flush(stdout)
    end
end
