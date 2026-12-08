# BP vs iCTMRG energies of the two-site thermal states on the double-layer network Z = Tr ρ^{1/2} ρ^{1/2 †} (the norm
# network of the purified state, bonds D² with ket and bra kept as separate layers): the energy at β, the object the
# paper computes with BP.
#
# usage: THERMAL_CELL=4x2 julia thermal_double.jl <state.npz> <χ1,χ2,...> [maxiter = 40]
# Energies by impurities: ⟨H_tri⟩ with H_tri inserted between ket and bra of a triangle, and each bond as
# Σ_α ⟨P^α_v P^α_w⟩, P^α = Σ_{i ∈ pair} S^α_i, with S^y S^y = −(iS^y)(iS^y) so that every tensor stays real.
println(stderr, "[", Libc.strftime(time()), "] julia started, loading packages"); flush(stderr)
include("thermal_ctm.jl")    # cell, classes, PAIRS, operators (its main block does not run when included)
using TensorNetworkQuantumSimulator: TensorNetworkState

function build_double(file)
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
        set!(ts, v, ITensor(arrays[isA(v)], s[v]..., legs(v)...))
    end
    return TensorNetworkState(TensorNetwork(ts, g)), s, g, class, D
end

# an operator on the physical spins of v from single-spin matrices: Σ_terms Π_k M_k, as an ITensor (s', s)
function spin_op(sv, terms)
    O = ITensor()
    for ms in terms
        t = ITensor(1.0)
        for k in 1:3
            m = get(ms, k, [1.0 0.0; 0.0 1.0])
            t *= ITensor(m, prime(sv[k]), sv[k])
        end
        O = isempty(inds(O)) ? t : O + t
    end
    return O
end

# ket, operator and bra of v: the bra's physical legs primed (to meet the operator), its ancillas shared with the ket
bra(ψ, s, v) = replaceinds(dag(prime(ψ[v])), prime.(s[v][4:6]), s[v][4:6])
with_op(ψ, s, v, O) = [ψ[v], O, bra(ψ, s, v)]
plain(ψ, s, v) = [ψ[v], replaceinds(dag(prime(ψ[v])), prime.(s[v]), s[v])]

# the impurities of every term of the cell
function double_terms(ψ, s, g, class, closed_site, closed_bond)
    terms = Dict{Any, Float64}()
    tri = Dict(v => sum(sgn * spin_op(s[v], [Dict(i => m, j => m)]) for (i, j) in ((1, 2), (2, 3), (1, 3)) for (m, sgn) in COMPONENTS) for v in VS)
    for p in POS
        v = vert(p)
        terms[p] = closed_site(p, with_op(ψ, s, v, tri[v]))
        for (d, q) in ((EAST, east(p)), (NORTH, north(p)))
            brickwall(p..., d) || continue
            w = vert(q)
            k = class[(v, w)]
            pv, pw = isA(v) ? PAIRS[k] : reverse(PAIRS[k])
            E = 0.0
            for (m, sgn) in COMPONENTS
                Ov = spin_op(s[v], [Dict(i => m) for i in pv])
                Ow = spin_op(s[w], [Dict(i => m) for i in pw])
                E += sgn * closed_bond(p, d, with_op(ψ, s, v, Ov), with_op(ψ, s, w, Ow))
            end
            terms[(p, d)] = E
        end
    end
    return terms
end

function double_bp(ψ, s, g, class)
    bpc = update(BeliefPropagationCache(ψ); maxiter = 500, tolerance = 1e-14)
    function closed_site(p, F)
        v = vert(p)
        ms = incoming_messages(bpc, [v])
        return scalar(ITensors.contract([ms; F])) / scalar(ITensors.contract([ms; plain(ψ, s, v)]))
    end
    function closed_bond(p, d, Fv, Fw)
        v, w = vert(p), vert(d == EAST ? east(p) : north(p))
        ms = incoming_messages(bpc, [v, w])
        return scalar(ITensors.contract([ms; Fv; Fw])) / scalar(ITensors.contract([ms; plain(ψ, s, v); plain(ψ, s, w)]))
    end
    return double_terms(ψ, s, g, class, closed_site, closed_bond)
end

function double_ctm(c, ψ, s, g, class)
    closed_site(p, F) = scalar(contract_site(c, p, F)) / scalar(contract_site(c, p, plain(ψ, s, vert(p))))
    function closed_bond(p, d, Fv, Fw)
        q = d == EAST ? east(p) : north(p)
        return scalar(contract_bond(c, p, d, Fv, Fw)) / scalar(contract_bond(c, p, d, plain(ψ, s, vert(p)), plain(ψ, s, vert(q))))
    end
    return double_terms(ψ, s, g, class, closed_site, closed_bond)
end

if abspath(PROGRAM_FILE) == @__FILE__
    file, χs = ARGS[1], parse.(Int, split(ARGS[2], ","))
    maxiter = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 40
    println(stderr, "[", Libc.strftime(time()), "] packages loaded, building the double-layer network"); flush(stderr)
    ψ, s, g, class, D = build_double(file)
    println(stderr, "[", Libc.strftime(time()), "] network built (D = $D), running BP"); flush(stderr)
    tag = replace(basename(file), ".npz" => "")
    t = @elapsed Ebp = energy_per_spin(double_bp(ψ, s, g, class))
    @printf("%s double cell %s D = %d: E_BP = %.10f (%.1f s)\n", tag, CELLNAME, D, Ebp, t)
    flush(stdout)
    cell = [vert(p) for p in POS]
    for χ in χs
        tc = @elapsed begin
            c = ICTMRGCache(ψ, cell, χ; bond = brickwall)
            obs(c) = energy_per_spin(double_ctm(c, ψ, s, g, class))
            c = update(c; projector = :half, observable = obs, tolerance = 1e-9, maxiter, verbose = true)
            E = obs(c)
        end
        @printf("RESULT %s double cell %s D = %d χ = %d E_BP = %.10f E_iCTMRG = %.10f diff = %.3e (%.1f s)\n", tag, CELLNAME, D, χ, Ebp, E, Ebp - E, tc)
        flush(stdout)
    end
end
