# Float64 readout of the energy and magnetisation from a Float32 state.
# The Float32 GPU contraction of the BP reduced density matrices is biased at large D and low T (D = 256, h = 0, beta = 100:
# e = -0.4986997 against -0.4986945 from the same state and messages contracted in Float64), and the thermodynamic
# integration of the entropy multiplies an energy error by beta. Here each site tensor is promoted to Float64, contracted
# with its two outer messages and its conjugate (tracing the ancillas), and the small result (D^2 x 8 x 8) is moved to
# the CPU, where the three-vertex density matrices and all expectation values are formed in Float64.
# Peak GPU memory: three site tensors in Float64 (3 x 8.6 GB at D = 256) on top of the Float32 state.
const _BV = ((2,1), (2,2), (2,3))
_free64!(t::ITensor) = (d = ITensors.NDTensors.data(ITensors.NDTensors.storage(t)); d isa CuArray && CUDA.unsafe_free!(d); nothing)

"""Double-layer of site `v` with the messages from the two bond vertices other than `vm`, ancillas traced; Float64, on the CPU."""
function _half64(t_bpc, s, v, vm)
    up = datatype(t_bpc) <: CuArray ? CuArray{Float64} : Vector{Float64}
    t = adapt(up)(network(t_bpc)[v]); X = t
    for vb in _BV
        vb == vm && continue
        Y = X * adapt(up)(message(t_bpc, NamedEdge(vb => v)))
        X === t || _free64!(X); X = Y
    end
    anc = s[v][4:6]
    E = X * replaceinds(dag(prime(t)), prime.(anc), anc)
    _free64!(X); _free64!(t)
    return adapt(Vector{Float64})(E)
end

"""Unnormalised BP density matrix of the physical spins of (1,1) and (3,1) across the bond vertex `vm` (as thermal_rdm)."""
function rdm64(t_bpc, s, vm)
    M = adapt(Vector{Float64})(network(t_bpc)[vm])
    return (_half64(t_bpc, s, (1,1), vm) * M) * (dag(prime(M)) * _half64(t_bpc, s, (3,1), vm))
end

"""Same expectation values as `energy` (ruby_functions.jl), from the Float64 density matrices."""
function energy64(t_bpc, s, Jt, Jh, Jd, h)
    A1, A2, A3 = s[(1,1)][1:3]; B1, B2, B3 = s[(3,1)][1:3]
    ex(ρ, o) = ITensors.tr(ρ * o)
    terms(pairs) = reduce(vcat, [ITensors.op("sisj", i, j) for (i, j) in pairs])
    ρ = rdm64(t_bpc, s, (2,1)); n = ITensors.tr(ρ)
    sz = sum(ex(ρ, ITensors.op("Z", i))[] for i in (A1, A2, A3, B1, B2, B3)) / n
    e = h * sz / 2
    e += Jt * sum(ex(ρ, o) for o in terms([(A1, A2), (A2, A3), (A1, A3), (B1, B2), (B2, B3), (B1, B3)])) / n
    e += Jh * sum(ex(ρ, o) for o in terms([(A2, B2), (A3, B1)])) / n + Jd * sum(ex(ρ, o) for o in terms([(A3, B2), (A2, B1)])) / n
    ρ = rdm64(t_bpc, s, (2,2)); n = ITensors.tr(ρ)
    e += Jh * sum(ex(ρ, o) for o in terms([(A1, B1), (A2, B3)])) / n + Jd * sum(ex(ρ, o) for o in terms([(A2, B1), (A1, B3)])) / n
    ρ = rdm64(t_bpc, s, (2,3)); n = ITensors.tr(ρ)
    e += Jh * sum(ex(ρ, o) for o in terms([(A1, B2), (A3, B3)])) / n + Jd * sum(ex(ρ, o) for o in terms([(A1, B3), (A3, B2)])) / n
    return e / 6, sz / 6
end
