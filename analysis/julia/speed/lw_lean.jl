# Memory-lean loop weight: the same single-hexagon weight as loop_weight in ruby_functions.jl, but the three
# double-layer arms A_k (D^4 each, 17 GB at D = 256 in Float32) are built one half at a time, the bond-vertex deltas
# are applied as index renamings instead of contractions, and every intermediate is freed as soon as it is used.
# Peak GPU memory is about 2 D^4 words (+ 2 D^4/nb) plus the network, instead of the ~6-7 D^4 of loop_weight.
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

# left half of arm k: v1 with its message and the bond vertex absorbed into it before the double layer is formed
# (so no extra D^4 intermediate); right half: v2 with its message
function _left(ρ_bpc, vm, e1)
    ρ = network(ρ_bpc); si = siteinds(ρ, (1,1))
    t = ρ[(1,1)] * ρ[vm]
    X = t * message(ρ_bpc, NamedEdge(e1))
    E = X * replaceinds(dag(prime(t)), prime.(si), si)
    _freeit!(X); _freeit!(t)
    return _rename(E, ρ; skip = vm)
end
_right(ρ_bpc, vm, e2) = _rename(_half(network(ρ_bpc), (3,1), message(ρ_bpc, NamedEdge(e2))), network(ρ_bpc); skip = vm)

# open index of the first left half (v1's bond to (2,2)), after the bond-vertex renaming
function _open_index(ρ)
    i = virtualind(ρ, NamedEdge((2,2) => (1,1)))
    x, y = inds(ρ[(2,2)])
    return i == y ? x : i
end

"""Tr(A1 A2 A3) as a chain of the six halves, P <- P * half. The ring is cut open at v1's (2,2) bond and the
unprimed copy of that index is split into `nb` blocks, so the running product holds D^4/nb words; at most
one full half (D^4) plus two blocks are alive at once. The halves are rebuilt for each block."""
function loop_weight_lean(ρ_bpc, s; kw...)
    ws = get(ENV, "LW_WSMIN", "1") == "1"
    ws && (Base.invokelatest(_install_ws_hook!); LW_WS_MIN[] = true)
    try
        return Base.invokelatest(_loop_weight_lean, ρ_bpc, s; kw...)
    finally
        LW_WS_MIN[] = false
    end
end

function _loop_weight_lean(ρ_bpc, s; nb = parse(Int, get(ENV, "LW_NB", "2")))
    GC.gc(true); CUDA.reclaim()
    ρ = network(ρ_bpc); dtype = datatype(ρ_bpc)
    a = _open_index(ρ); D = dim(a); nb = clamp(nb, 1, D); bs = cld(D, nb); nb = cld(D, bs)   # no empty blocks at small D
    out = 0.0
    for b in 1:nb
        r = ((b - 1) * bs + 1):min(b * bs, D)
        ab = Index(length(r), "blk")
        pr = zeros(Float32, D, length(r)); for (k, j) in enumerate(r); pr[j, k] = 1; end
        Pr = adapt(dtype)(ITensor(pr, a, ab))
        P = nothing
        for (k, (vm, e1, e2)) in enumerate(LW_ARMS)
            L = _left(ρ_bpc, vm, e1)
            if P === nothing
                P = L * Pr; _freeit!(L)
            else
                Q = P * L; _freeit!(P); _freeit!(L); P = Q
            end
            R = _right(ρ_bpc, vm, e2)
            if k < length(LW_ARMS)
                Q = P * R; _freeit!(P); _freeit!(R); P = Q
            else
                Rb = R * Pr; _freeit!(R)
                out += (P * Rb)[]; _freeit!(P); _freeit!(Rb)
            end
        end
        GC.gc(true); CUDA.reclaim()
    end
    return out
end


# cuTENSOR's default workspace preference can request scratch buffers of several GB for these D^4 contractions
# (a 24 GB request killed the loop weight on an 80 GB H100 at D = 256; 1.5 GB at D = 128). During the loop weight the
# workspace estimate is forced to the minimal preference through a flag read inside cuTENSOR's estimate wrapper
# (installed once). An earlier version redefined the constant WORKSPACE_DEFAULT instead; that did not reach callers
# already compiled (e.g. by loop weights at small D early in a run). The flag is cleared afterwards because the
# minimal workspace slows the cooling contractions.
const LW_WS_MIN = Ref(false)
const _WS_HOOK = Ref(false)
function _install_ws_hook!()
    (_WS_HOOK[] || !isdefined(Main, :cuTENSOR)) && return
    # replaces the @checked wrapper (same signature) once; a method redefinition invalidates every compiled caller
    Core.eval(Main.cuTENSOR, quote
        function cutensorEstimateWorkspaceSize(handle, desc, planPref, workspacePref, workspaceSizeEstimate)
            wp = $(LW_WS_MIN)[] ? CUTENSOR_WORKSPACE_MIN : workspacePref
            check() do
                unchecked_cutensorEstimateWorkspaceSize(handle, desc, planPref, wp, workspaceSizeEstimate)
            end
        end
    end)
    _WS_HOOK[] = true
    return
end
