# Memory-lean loop weight: the same single-hexagon weight as loop_weight in ruby_functions.jl, but the three
# double-layer arms A_k (D^4 each, 17 GB at D = 256 in Float32) are built one half at a time, the bond-vertex deltas
# are applied as index renamings instead of contractions, and every intermediate is freed as soon as it is used.
# Peak GPU memory is about 3 D^4 words plus the network, instead of the ~6-7 D^4 of loop_weight (out of memory at D = 256).
const LW_ARMS = (((2,1), (2,3) => (1,1), (2,2) => (3,1)),
                 ((2,2), (2,1) => (1,1), (2,3) => (3,1)),
                 ((2,3), (2,2) => (1,1), (2,1) => (3,1)))

_freeit!(t::ITensor) = (d = ITensors.NDTensors.data(ITensors.NDTensors.storage(t)); d isa CuArray && CUDA.unsafe_free!(d); nothing)

function _half(ρ, v, m)
    t = ρ[v]; si = siteinds(ρ, v)
    td = replaceinds(dag(prime(t)), prime.(si), si)
    X = t * m
    E = X * td
    _freeit!(X)
    return E
end

function _rename(A, ρ; skip = nothing)
    # bond-vertex deltas of loop_weight: identify the two virtual indices of every bond vertex (and their primes)
    for vb in ((2,1), (2,2), (2,3))
        vb == skip && continue   # the arm's own bond vertex is internal to the arm (contracted with the right half)
        x, y = inds(ρ[vb])
        A = replaceinds(A, (y, y'), (x, x'))
    end
    return A
end

# left half of arm k: v1 with its message, times the bond vertex (double layer); right half: v2 with its message
function _left(ρ_bpc, vm, e1)
    ρ = network(ρ_bpc)
    E1 = _half(ρ, (1,1), message(ρ_bpc, NamedEdge(e1)))
    w = ρ[vm]; X = E1 * w; _freeit!(E1)
    Y = X * dag(prime(w)); _freeit!(X)
    return _rename(Y, ρ; skip = vm)
end
_right(ρ_bpc, vm, e2) = _rename(_half(network(ρ_bpc), (3,1), message(ρ_bpc, NamedEdge(e2))), network(ρ_bpc); skip = vm)

"""Tr(A1 A2 A3) as a chain of the six halves, P <- P * half, so at most three D^4 tensors are alive at once
(about 51 GB at D = 256 in Float32, plus the network)."""
function loop_weight_lean(ρ_bpc, s)
    P = nothing
    for (k, (vm, e1, e2)) in enumerate(LW_ARMS)
        L = _left(ρ_bpc, vm, e1)
        if P === nothing
            P = L
        else
            Q = P * L; _freeit!(P); _freeit!(L); P = Q
        end
        R = _right(ρ_bpc, vm, e2)
        if k < length(LW_ARMS)
            Q = P * R; _freeit!(P); _freeit!(R); P = Q
        else
            out = (P * R)[]; _freeit!(P); _freeit!(R)
            return out
        end
    end
end
