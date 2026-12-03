# Infinite CTMRG: the environment of a network that tiles the plane with a rectangular unit cell of
# the square lattice, by the directional corner transfer matrix renormalization group (Orús & Vidal,
# PRB 80, 094403) with the unit cell and projectors of Corboz et al. (PRL 113, 046402). The network
# is given on its unit cell, as for BP on a periodic lattice: a graph whose edges include those that
# wrap around the cell. A lattice whose sites have fewer than four neighbours is drawn on the square
# lattice with some bonds missing, e.g. the honeycomb lattice as a brick wall (see `brickwall`).
#
# Every position p = (x, y) of the cell has an environment of eight tensors: the corners C_k(p),
# k = 1 (NW), 2 (NE), 3 (SE), 4 (SW), and the edges T_k(p), k = 1 (N), 2 (E), 3 (S), 4 (W), the last
# carrying the legs of p's site in direction k. Edge k's boundary runs in direction k + 1, and the cut
# between p and p + step(k + 1) on it is a leg shared by T_k(p), T_k(p + step(k + 1)), C_{k+1}(p) and
# C_k(p + step(k + 1)). A move absorbs the cell, one column at a time, into the boundary of one side;
# the other sides are the same move on the lattice rotated by quarter turns, so only the move toward
# the east (the left move) is written out, in the coordinates of a rotated frame.

const NORTH, EAST, SOUTH, WEST = 1, 2, 3, 4
const STEPS = ((0, 1), (1, 0), (0, -1), (-1, 0))

"""
    ICTMRGCache(network, cell::AbstractMatrix, env_maxdim::Integer; bond = (x, y, d) -> true)

Infinite CTMRG environments for a network that tiles the plane with the unit cell `cell` of the
square lattice. Call `update` on it to converge them, then `site_rdm`, `bond_rdm`, `contract_site`,
`contract_bond` or `freenergy` (per site, for a partition function).

# Arguments
- `network`: A `TensorNetwork` or `TensorNetworkState` on the unit cell's graph, whose edges include
  the ones that wrap around the cell (as for BP on the infinite lattice).
- `cell::AbstractMatrix`: `cell[x, y]` is the vertex at position `(x, y)`, with x increasing to the
  east and y to the north; the lattice repeats it with period `size(cell)`.
- `env_maxdim::Integer`: The bond dimension χ of the boundary.

# Keyword Arguments
- `bond = (x, y, d) -> true`: Whether position `(x, y)` has a bond in direction `d` (`NORTH = 1`,
  `EAST = 2`; south and west are the north and east bonds of the neighbours). A bond joins the
  vertices of its two positions by their edge in the graph. The bonds around each position must be
  exactly the edges of its vertex.

# Returns
- An `ICTMRGCache`, its boundary of dimension one, to be converged with `update`.
"""
struct ICTMRGCache{V, N}
    network::N
    cell::Matrix{V}
    legs::Dict{NTuple{3, Int}, Vector{Index}}  # (x, y, d) → the network's legs out of (x, y) in direction d
    env_maxdim::Int
    corners::Dict{NTuple{3, Int}, Tensor}      # (x, y, k) → C_k(x, y)
    edges::Dict{NTuple{3, Int}, Tensor}        # (x, y, k) → T_k(x, y)
    sequences::Dict{Any, Any}                  # contraction orders, by the structure of the tensor list
end

network(cache::ICTMRGCache) = cache.network
cellsize(cache::ICTMRGCache) = size(cache.cell)

Base.copy(cache::ICTMRGCache) = ICTMRGCache(
    cache.network, cache.cell, cache.legs, cache.env_maxdim, copy(cache.corners), copy(cache.edges), cache.sequences
)

# The position `steps` away from (x, y), in the cell.
function shift(cache::ICTMRGCache, (x, y), d, n = 1)
    Lx, Ly = cellsize(cache)
    return (mod1(x + n * STEPS[d][1], Lx), mod1(y + n * STEPS[d][2], Ly))
end

function ICTMRGCache(network, cell::AbstractMatrix, env_maxdim::Integer; bond = (x, y, d) -> true)
    Lx, Ly = size(cell)
    g = graph(network)
    V = eltype(cell)
    legs = Dict{NTuple{3, Int}, Vector{Index}}()
    for x in 1:Lx, y in 1:Ly, d in 1:4
        xn, yn = mod1(x + STEPS[d][1], Lx), mod1(y + STEPS[d][2], Ly)
        present = d <= EAST ? bond(x, y, d) : bond(xn, yn, d - 2)
        u, w = cell[x, y], cell[xn, yn]
        if present
            has_edge(g, u, w) || throw(ArgumentError("ICTMRGCache: positions $((x, y)) and $((xn, yn)) are bonded, but $u and $w are not neighbours"))
            legs[(x, y, d)] = collect(virtualinds(network, NamedEdge(u => w)))
        else
            legs[(x, y, d)] = Index[]
        end
    end
    for x in 1:Lx, y in 1:Ly
        v = cell[x, y]
        used = reduce(vcat, [legs[(x, y, d)] for d in 1:4])
        all_legs = unique(reduce(vcat, [collect(virtualinds(network, NamedEdge(v => u))) for u in neighbors(g, v)]; init = Index[]))
        (allunique(used) && issetequal(used, all_legs)) ||
            throw(ArgumentError("ICTMRGCache: the bonds around position $((x, y)) are not the edges of $v, each once"))
    end
    cache = ICTMRGCache{V, typeof(network)}(
        network, Matrix{V}(cell), legs, Int(env_maxdim),
        Dict{NTuple{3, Int}, Tensor}(), Dict{NTuple{3, Int}, Tensor}(), Dict{Any, Any}()
    )
    return initialize_environment!(cache)
end

"""
    brickwall(Lx, Ly)

The bond rule drawing the honeycomb lattice as a brick wall on the square lattice: every horizontal
bond, and the vertical bonds above the positions with x + y even. Pass it as `bond` to `ICTMRGCache`.
"""
brickwall(x, y, d) = d == EAST || iseven(x + y)

# The legs of the site at a position in direction d, with their bra copies for a state.
site_legs(cache::ICTMRGCache, p, d) = message_legs(network(cache), cache.legs[(p..., d)])
site_factors(cache::ICTMRGCache, p) = bp_factors(network(cache), cache.cell[p...])

# A boundary vector on the legs `l` of a site: the identity between ket and bra for a state, ones
# otherwise.
initial_boundary(::AbstractTensorNetwork, l, ref) = adapt_like(ref, from_array(ones(scalartype(ref), dim.(l)...), l))
function initial_boundary(ψ::TensorNetworkState, l, ref)
    kets = l[1:(length(l) ÷ 2)]
    return reduce(*, (adapt_like(ref, dense(delta(i, dag(prime(i))))) for i in kets))
end

# Every corner and edge starts with boundary legs of dimension one.
function initialize_environment!(cache::ICTMRGCache)
    Lx, Ly = cellsize(cache)
    ref = first(site_factors(cache, (1, 1)))
    T = scalartype(ref)
    cut = Dict((p..., k) => new_index(1; tags = "Link,ictm") for p in Iterators.product(1:Lx, 1:Ly), k in 1:4)
    trivial(is) = adapt_like(ref, from_array(ones(T, ones(Int, length(is))...), is))
    for p in Iterators.product(1:Lx, 1:Ly), k in 1:4
        before = cut[(shift(cache, p, mod1(k + 1, 4), -1)..., k)]
        cache.corners[(p..., k)] = trivial([before, cut[(p..., mod1(k - 1, 4))]])
        T_k = trivial([before, cut[(p..., k)]])
        l = site_legs(cache, p, k)
        cache.edges[(p..., k)] = isempty(l) ? T_k : T_k * initial_boundary(network(cache), l, ref)
    end
    return cache
end

# A frame turned by r quarter turns counterclockwise: its direction d is the cell's direction d + r,
# and its position (i, j) is the cell's i steps to the frame's east and j to its north.
frame_dir(r, d) = mod1(d + r, 4)
function frame_position(cache::ICTMRGCache, r, i, j)
    ex, ey = STEPS[frame_dir(r, EAST)], STEPS[frame_dir(r, NORTH)]
    Lx, Ly = cellsize(cache)
    return (mod1(i * ex[1] + j * ey[1], Lx), mod1(i * ex[2] + j * ey[2], Ly))
end
frame_size(cache::ICTMRGCache, r) = iseven(r) ? cellsize(cache) : reverse(cellsize(cache))

corner(cache::ICTMRGCache, r, k, i, j) = cache.corners[(frame_position(cache, r, i, j)..., frame_dir(r, k))]
edge(cache::ICTMRGCache, r, k, i, j) = cache.edges[(frame_position(cache, r, i, j)..., frame_dir(r, k))]
site_legs(cache::ICTMRGCache, r, d, i, j) = site_legs(cache, frame_position(cache, r, i, j), frame_dir(r, d))
site_factors(cache::ICTMRGCache, r, i, j) = site_factors(cache, frame_position(cache, r, i, j))

contract_env(cache::ICTMRGCache, ts::Vector) = contract_memoized(cache.sequences, ts)

# The enlarged corner k (in the frame) at (i, j): its corner, the two edges beside it and the site.
function enlarged_corner(cache::ICTMRGCache, r, k, i, j)
    ts = Tensor[corner(cache, r, k, i, j), edge(cache, r, k, i, j), edge(cache, r, mod1(k - 1, 4), i, j)]
    Q = contract_env(cache, [ts; site_factors(cache, r, i, j)])
    return Q / norm(Q)
end

# The projectors on the west boundary of column i, at the cut between rows j and j + 1. `:full`:
# from the halves of the 2 × 2 block of enlarged corners above and below the cut (Corboz et al.).
# `:half`: from the two enlarged corners west of it only, which see the cut through their east
# legs alone. The full halves meet on the cut at column i + 1 too, so they keep at most the
# dimension of that cut: on a lattice with missing bonds (the brick wall) a boundary can't grow
# through them, and it is grown with `:half` first.
function west_projectors(cache::ICTMRGCache, r, i, j, Q, mode)
    ins = Index[only(commoninds(corner(cache, r, 1, i, j), edge(cache, r, WEST, i, j))); site_legs(cache, r, NORTH, i, j)]
    if mode === :full
        upper = Q(1, i, j + 1) * Q(2, i + 1, j + 1)
        lower = Q(4, i, j) * Q(3, i + 1, j)
    else
        upper, lower = Q(1, i, j + 1), Q(4, i, j)
    end
    # the halves meet on the cut, and on the east cut, which the projectors don't cut
    rest = setdiff(commoninds(upper, lower), ins)
    lower = replaceinds(lower, rest, sim.(rest))
    return cut_projectors(upper / norm(upper), lower / norm(lower), ins, cache.env_maxdim)
end

# Above this many columns the truncated SVD of the halves' product is randomized.
const RANDOMIZED_SVD = Ref(1000)

# The projector pair at a cut, as `projector_pair` returns it, from the halves A (its P_A side) and B
# meeting on the legs `ins`: with Aᵀ B = U S V† truncated to `maxdim` (and `rtol`), P_A = B V S^(-1/2)
# and P_B = A Ū S^(-1/2). Large products are never formed: their leading singular vectors are found
# by a randomized range finder with power iterations (Halko, Martinsson & Tropp). The factorization
# runs on dense host arrays, as the ring solver of the :eig projector in ctmrg.jl does.
function cut_projectors(A, B, ins, maxdim; rtol = 1.0e-12, oversample = 16, power = 2)
    ra, rb = uniqueinds(A, ins), uniqueinds(B, ins)
    n, na, nb = prod(dim, ins), prod(dim, ra; init = 1), prod(dim, rb; init = 1)
    matrix(t, rows, cols) = reshape(Array(array(t, [rows; cols]...)), prod(dim, rows; init = 1), prod(dim, cols; init = 1))
    Am, Bm = matrix(A, ins, ra), matrix(B, ins, rb)
    k = min(maxdim + oversample, na, nb)
    if min(na, nb) <= RANDOMIZED_SVD[] || 2k >= min(na, nb)
        F = svd(transpose(Am) * Bm)
        U, S, V = F.U, F.S, F.V
    else
        # range of M = Aᵀ B, M' = B' Ā
        rng = Xoshiro(na + nb)
        Y = transpose(Am) * (Bm * randn(rng, eltype(Bm), nb, k))
        for _ in 1:power
            Q = Matrix(qr(Y).Q)
            Z = Matrix(qr(Bm' * (conj(Am) * Q)).Q)
            Y = transpose(Am) * (Bm * Z)
        end
        Q = Matrix(qr(Y).Q)
        F = svd(transpose(Am * conj(Q)) * Bm)
        U, S, V = Q * F.U, F.S, F.V
    end
    keep = max(1, min(maxdim, count(>(rtol * S[1]), S)))
    U, S, V = U[:, 1:keep], S[1:keep], V[:, 1:keep]
    w = new_index(keep; tags = "Link,ictm")
    whiten = Diagonal(inv.(sqrt.(S)))
    PA = from_array(reshape(Bm * V * whiten, dim.(ins)..., keep), [ins; w])
    PB = from_array(reshape(Am * conj(U) * whiten, dim.(ins)..., keep), [ins; dag(w)])
    return adapt_like(A, PA), adapt_like(A, PB), w
end

# The west boundary of column i absorbs it, becoming that of column i + 1.
function west_move!(cache::ICTMRGCache, r, i; mode = :full)
    _, Ly = frame_size(cache, r)
    memo = Dict{Any, Tensor}()
    Q(k, i, j) = get!(() -> enlarged_corner(cache, r, k, i, j), memo, (k, frame_position(cache, r, i, j)))
    P = [west_projectors(cache, r, i, j, Q, mode) for j in 1:Ly]
    empty!(memo)
    PA(j) = P[mod1(j, Ly)][1]
    PB(j) = P[mod1(j, Ly)][2]
    normalized(t) = t / norm(t)
    new = map(1:Ly) do j
        C1 = contract_env(cache, Tensor[corner(cache, r, 1, i, j), edge(cache, r, NORTH, i, j), PA(j)])
        T4 = contract_env(cache, [Tensor[PB(j), edge(cache, r, WEST, i, j)]; site_factors(cache, r, i, j); Tensor[PA(j - 1)]])
        C4 = contract_env(cache, Tensor[corner(cache, r, 4, i, j), edge(cache, r, SOUTH, i, j), PB(j - 1)])
        return normalized.((C1, T4, C4))
    end
    for j in 1:Ly
        p = frame_position(cache, r, i + 1, j)
        cache.corners[(p..., frame_dir(r, 1))], cache.edges[(p..., frame_dir(r, WEST))], cache.corners[(p..., frame_dir(r, 4))] = new[j]
    end
    return cache
end

# One sweep: every column absorbed into each of the four boundaries in turn.
function sweep!(cache::ICTMRGCache; mode = :full)
    for r in (0, 2, 1, 3)
        Lx, _ = frame_size(cache, r)
        for i in 1:Lx
            west_move!(cache, r, i; mode)
        end
    end
    return cache
end

boundary_dims(cache::ICTMRGCache) = Dict(key => dim.(inds(C)) for (key, C) in cache.corners)

# The singular values of every corner, normalised: the signal of convergence.
function corner_spectra(cache::ICTMRGCache)
    return Dict(key => begin
        _, S, _ = svd(C, [first(inds(C))])
        s = sort(abs.(diag(Matrix(array(S)))); rev = true)
        s / sum(s)
    end for (key, C) in cache.corners)
end

function spectrum_change(a, b)
    return maximum(keys(a)) do key
        x, y = a[key], b[key]
        n = max(length(x), length(y))
        sum(abs, [x; zeros(n - length(x))] - [y; zeros(n - length(y))])
    end
end

"""
    update(cache::ICTMRGCache; projector = :full, observable = nothing, tolerance = 1e-10, maxiter = 100, miniter = 3, verbose = false)

Sweep the boundary of an `ICTMRGCache` until the singular values of its corners (normalised to sum
one) change by less than `tolerance` (largest l¹ change over the corners), or `observable(cache)`
(a number) does if it is given, or for `maxiter` sweeps.

# Keyword Arguments
- `projector::Symbol = :full`: `:full` (Corboz et al.) projectors from the 2 × 2 block of enlarged
  corners around each cut; the boundary is first grown with `:half` projectors, from the two enlarged
  corners beside the cut, until its dimensions stop changing. `:half` throughout is cheaper per
  sweep and less accurate at a given χ.

# Returns
- An updated copy of the cache.
"""
function update(
        cache::ICTMRGCache; projector::Symbol = :full, observable = nothing, tolerance::Union{Real, Nothing} = 1.0e-10,
        maxiter::Integer = 100, miniter::Integer = 3, verbose::Bool = false
    )
    projector in (:full, :half) || throw(ArgumentError("projector must be :full or :half, got $(repr(projector))"))
    cache = copy(cache)
    previous = nothing
    growing = true
    for n in 1:maxiter
        before = boundary_dims(cache)
        mode = growing ? :half : projector
        t = @elapsed sweep!(cache; mode)
        growing &= boundary_dims(cache) != before
        isnothing(tolerance) && continue
        current = isnothing(observable) ? corner_spectra(cache) : observable(cache)
        change = isnothing(previous) ? Inf : isnothing(observable) ? spectrum_change(current, previous) : abs(current - previous)
        previous = current
        verbose && println("  iCTMRG sweep $n ($mode, χ ≤ $(maximum(maximum, values(boundary_dims(cache))))): Δ$(isnothing(observable) ? "(corner spectra)" : " = $current,") $change ($(round(t; digits = 2)) s)")
        verbose && flush(stdout)
        n >= miniter && !growing && change <= tolerance && return cache
    end
    isnothing(tolerance) || (verbose ? println("iCTMRG did not converge to $tolerance in $maxiter sweeps") : @warn("iCTMRG did not converge to $tolerance in $maxiter sweeps"))
    return cache
end

# The eight tensors around position p.
environment(cache::ICTMRGCache, p) = Tensor[[cache.corners[(p..., k)] for k in 1:4]; [cache.edges[(p..., k)] for k in 1:4]]

"""
    contract_site(cache::ICTMRGCache, p, factors)

Contract the environment of position `p` with `factors` in place of its site (e.g. the norm factors
with an operator inserted, or an impurity tensor).
"""
contract_site(cache::ICTMRGCache, p, factors) = contract_env(cache, [environment(cache, p); factors])

# The half of the environment of a bond on p's side, in the frame r in which the bond points east:
# p's corners and edges except those to its east, with the factors.
function west_half(cache::ICTMRGCache, r, p, factors)
    ks = frame_dir.(r, (1, 4))                # NW and SW corners
    es = frame_dir.(r, (NORTH, WEST, SOUTH))
    return contract_env(cache, [Tensor[cache.corners[(p..., k)] for k in ks]; Tensor[cache.edges[(p..., k)] for k in es]; factors])
end
function east_half(cache::ICTMRGCache, r, p, factors)
    ks = frame_dir.(r, (2, 3))
    es = frame_dir.(r, (NORTH, EAST, SOUTH))
    return contract_env(cache, [Tensor[cache.corners[(p..., k)] for k in ks]; Tensor[cache.edges[(p..., k)] for k in es]; factors])
end

"""
    contract_bond(cache::ICTMRGCache, p, d, factors_p, factors_q)

Contract the environment of the two positions `p` and its neighbour `q` in direction `d` (`EAST` or
`NORTH`) with `factors_p` and `factors_q` in place of their sites.
"""
function contract_bond(cache::ICTMRGCache, p, d, factors_p, factors_q)
    r = mod(d - EAST, 4)       # the frame in which d points east
    q = shift(cache, p, d)
    return west_half(cache, r, p, factors_p) * east_half(cache, r, q, factors_q)
end

rdm_factors(cache::ICTMRGCache, p) = norm_factors(network(cache), [cache.cell[p...]]; op_strings = v -> "ρ")

"""
    site_rdm(cache::ICTMRGCache, p)
    bond_rdm(cache::ICTMRGCache, p, d)

The reduced density matrix (normalised) of the site at position `p` of a state, or of it and its
neighbour in direction `d` (`EAST` or `NORTH`): site legs unprimed (ket) and primed (bra).
"""
site_rdm(cache::ICTMRGCache, p) = normalize_rdm(contract_site(cache, p, rdm_factors(cache, p)))
bond_rdm(cache::ICTMRGCache, p, d) = normalize_rdm(contract_bond(cache, p, d, rdm_factors(cache, p), rdm_factors(cache, shift(cache, p, d))))

# The cut across the bond from p to its neighbour in direction d (EAST or NORTH): the boundary
# between them, without their sites.
function bond_cut(cache::ICTMRGCache, p, d)
    r = mod(d - EAST, 4)
    q = shift(cache, p, d)
    west = Tensor[cache.corners[(q..., frame_dir(r, 1))], cache.edges[(q..., frame_dir(r, WEST))], cache.corners[(q..., frame_dir(r, 4))]]
    east = Tensor[cache.corners[(p..., frame_dir(r, 2))], cache.edges[(p..., frame_dir(r, EAST))], cache.corners[(p..., frame_dir(r, 3))]]
    return contract_env(cache, [west; east])
end

# The ring of the four corners around the plaquette north-east of p.
function plaquette_ring(cache::ICTMRGCache, p)
    pe, pn = shift(cache, p, EAST), shift(cache, p, NORTH)
    pne = shift(cache, pe, NORTH)
    return contract_env(cache, Tensor[cache.corners[(p..., 2)], cache.corners[(pe..., 1)], cache.corners[(pne..., 4)], cache.corners[(pn..., 3)]])
end

"""
    freenergy(cache::ICTMRGCache)

The free energy per site, `-ln Z / N`, of the network, by the CTM estimator: per position, the
closed environment of its site, over the cuts across its east and north bonds, times the ring of
corners of the plaquette to its north-east. Every corner and edge enters with net count zero, so
their normalisations drop out.
"""
function freenergy(cache::ICTMRGCache)
    Lx, Ly = cellsize(cache)
    lnZ = 0.0
    for p in Iterators.product(1:Lx, 1:Ly)
        lnZ += principal_log(scalar(contract_site(cache, p, site_factors(cache, p))))
        lnZ -= principal_log(scalar(bond_cut(cache, p, EAST))) + principal_log(scalar(bond_cut(cache, p, NORTH)))
        lnZ += principal_log(scalar(plaquette_ring(cache, p)))
    end
    return -lnZ / (Lx * Ly)
end
