# Float64 readout of the energy and magnetisation from a Float32 state.
#
# Long sums in Float32 on the GPU are inaccurate: the double-layer contraction of a site tensor with its conjugate
# (sums of D^2 x 8 terms) comes out with a relative error of ~5e-5, systematically too small (D = 128; the same
# contraction in Float32 on the CPU is accurate to 1e-6, see diag_bias.jl). This enters the readout twice:
#   (i)  the BP density matrices contracted in Float32:   e = -0.4986997  (D = 256, h = 0, beta = 100, as measured in the run)
#   (ii) the Float32 BP messages, contracted in Float64:  e = -0.4986941
#   Float64 messages and Float64 contraction:             e = -0.4986960
# and the thermodynamic integration of the entropy multiplies an energy error by beta. The evolution itself is not
# sensitive to this (the messages only set the gauge of the truncation).
#
# Here the two site tensors are promoted to Float64 once; each round contracts the six double-layers (site v, with the
# messages from the two bond vertices other than vm, ancillas traced) on the GPU in Float64 and moves the small results
# (D^2 x 8 x 8) to the CPU, where the density matrices and expectation values are formed. Tracing the physical legs of
# the same six tensors gives the BP update of the messages, so every round is one (sequential) Float64 BP sweep and one readout.
# `rounds` sweeps (default 3) are followed by an Aitken extrapolation of the energy; "conv" is the last change.
# Peak GPU memory: four site tensors in Float64 (4 x 8.6 GB at D = 256) on top of the Float32 state.
const _BV = ((2,1), (2,2), (2,3))
const _SITES = ((1,1), (3,1))
_free64!(t::ITensor) = (d = ITensors.NDTensors.data(ITensors.NDTensors.storage(t)); d isa CuArray && CUDA.unsafe_free!(d); nothing)
_cpu64(t::ITensor) = adapt(Vector{Float64})(t)

"""Double-layer of the (Float64) site tensor `t` with the two messages `ms`, ancillas `anc` traced; on the CPU."""
function _half64(t::ITensor, ms, anc, up)
    X = t
    for m in ms
        Y = X * adapt(up)(m)
        X === t || _free64!(X); X = Y
    end
    E = X * replaceinds(dag(prime(t)), prime.(anc), anc)
    X === t || _free64!(X)
    return _cpu64(E)
end

"""Expectation values of `energy` (ruby_functions.jl) from the six double-layers H[(v, vm)] and the bond matrices Mb[vm]."""
function _energy_from_halves(H, Mb, s, Jt, Jh, Jd, h)
    A1, A2, A3 = s[(1,1)][1:3]; B1, B2, B3 = s[(3,1)][1:3]
    rdm(vm) = (H[((1,1), vm)] * Mb[vm]) * (dag(prime(Mb[vm])) * H[((3,1), vm)])
    ex(ρ, o) = real(ITensors.tr(ρ * o)[])
    terms(pairs) = reduce(vcat, [ITensors.op("sisj", i, j) for (i, j) in pairs])
    ρ = rdm((2,1)); n = real(ITensors.tr(ρ)[])
    sz = sum(ex(ρ, ITensors.op("Z", i)) for i in (A1, A2, A3, B1, B2, B3)) / n
    e = h * sz / 2
    e += Jt * sum(ex(ρ, o) for o in terms([(A1, A2), (A2, A3), (A1, A3), (B1, B2), (B2, B3), (B1, B3)])) / n
    e += Jh * sum(ex(ρ, o) for o in terms([(A2, B2), (A3, B1)])) / n + Jd * sum(ex(ρ, o) for o in terms([(A3, B2), (A2, B1)])) / n
    ρ = rdm((2,2)); n = real(ITensors.tr(ρ)[])
    e += Jh * sum(ex(ρ, o) for o in terms([(A1, B1), (A2, B3)])) / n + Jd * sum(ex(ρ, o) for o in terms([(A2, B1), (A1, B3)])) / n
    ρ = rdm((2,3)); n = real(ITensors.tr(ρ)[])
    e += Jh * sum(ex(ρ, o) for o in terms([(A1, B2), (A3, B3)])) / n + Jd * sum(ex(ρ, o) for o in terms([(A1, B3), (A3, B2)])) / n
    return e / 6, sz / 6
end

"""Energy and magnetisation per spin in Float64, with `rounds` Float64 BP sweeps of the messages.
Returns (e, m, info) with info = (es = energies of the rounds, conv = last change of the energy)."""
function energy64(t_bpc, s, Jt, Jh, Jd, h; rounds::Int = parse(Int, get(ENV, "E64_ROUNDS", "3")))
    gpu = datatype(t_bpc) <: CuArray
    up = gpu ? CuArray{Float64} : Vector{Float64}
    own = eltype(datatype(t_bpc)) != Float64          # promotion makes a copy that we may free
    T = Dict(v => adapt(up)(network(t_bpc)[v]) for v in _SITES)
    Mb = Dict(vm => _cpu64(network(t_bpc)[vm]) for vm in _BV)
    msg = Dict((vb, v) => _cpu64(message(t_bpc, NamedEdge(vb => v))) for vb in _BV, v in _SITES)
    trs = Dict(v => reduce(*, [ITensors.delta(i, i') for i in s[v][1:3]]) for v in _SITES)
    es = Float64[]; m = 0.0
    H = Dict{Any, ITensor}()
    for k in 0:rounds
        # one sequential BP sweep: (1,1) -> bond vertices -> (3,1), then back. A simultaneous update of the two
        # sublattices has an undamped period-2 mode and does not converge.
        for (v, w) in (((1,1), (3,1)), ((3,1), (1,1)))
            for vm in _BV
                H[(v, vm)] = _half64(T[v], [msg[(vb, v)] for vb in _BV if vb != vm], s[v][4:6], up)
            end
            (k == rounds && v == (3,1)) && break
            for vm in _BV
                out = ((H[(v, vm)] * trs[v]) * Mb[vm]) * dag(prime(Mb[vm]))
                msg[(vm, w)] = out / norm(out)
            end
        end
        e, m = _energy_from_halves(H, Mb, s, Jt, Jh, Jd, h); push!(es, e)
    end
    if own; for v in _SITES; _free64!(T[v]); end; end
    e = es[end]
    if rounds >= 2                                   # Aitken extrapolation of the geometric convergence
        d1, d2 = es[end-1] - es[end-2], es[end] - es[end-1]
        (abs(d2) < abs(d1) && d1 != d2) && (e = es[end] - d2^2 / (d2 - d1))
    end
    return e, m, (es = es, conv = length(es) > 1 ? es[end] - es[end-1] : 0.0)
end
