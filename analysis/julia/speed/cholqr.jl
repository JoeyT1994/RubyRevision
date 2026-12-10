# Float32-only replacement for the QR in the bond update: shifted CholeskyQR3 (Fukaya, Kannan, Nakatsukasa, Zhang,
# Yamamoto, SIAM J. Sci. Comput. 42, A477 (2020)). X = QR from Gram GEMMs, Cholesky and triangular solves, all in
# Float32 on the GPU; the shift regularizes the first pass and two more passes restore orthogonality of Q to O(eps).
using LinearAlgebra: cholesky!, issuccess, Hermitian, UpperTriangular, rdiv!, mul!, tr, I

function _cholpass!(G, X, c)
    mul!(G, X', X)
    G .= (G .+ G') ./ 2
    n = size(G, 1); g = maximum(Array(view(G, diagind_gpu(G))))
    shift = c * n * eps(eltype(G)) * g
    G0 = copy(G)
    for attempt in 1:8
        G[diagind_gpu(G)] .+= shift
        F = cholesky!(Hermitian(G, :U); check = false)
        if issuccess(F)
            R = triu(G)
            rdiv!(X, UpperTriangular(R))     # X ← X R⁻¹ in place (trsm)
            return R
        end
        copyto!(G, G0); shift *= 10
    end
    error("shifted Cholesky failed")
end
diagind_gpu(G) = (1:size(G, 1)) .+ (0:size(G, 1)-1) .* size(G, 1)
triu(G) = (n = size(G, 1); G .* (CuArray(1:n)' .>= CuArray(1:n)))

"""Q, R of the matrix ψ with rows = all indices except `cinds`, columns = `cinds` (like ITensors.qr(ψ, rowinds))."""
function cholqr3(ψ::ITensor, cinds)
    rinds = uniqueinds(ψ, cinds)
    m, n = prod(dim.(rinds)), prod(dim.(cinds))
    X = reshape(copy(ITensors.array(ψ, rinds..., cinds...)), m, n)
    T = eltype(X); G = similar(X, n, n)
    R1 = _cholpass!(G, X, 1.0)
    R2 = _cholpass!(G, X, 0.1)
    R3 = _cholpass!(G, X, 0.01)
    R = R3 * R2 * R1
    r = Index(n, "Rcq")
    Q = ITensors.itensor(reshape(X, dim.(rinds)..., n), rinds..., r)
    Rt = ITensors.itensor(reshape(CuArray(R), n, dim.(cinds)...), r, cinds...)
    return Q, Rt
end

# The bond update of simple_update_iTNS (ruby_functions.jl) with the two QRs replaced by cholqr3; everything else identical.
function simple_update_iTNS_cq(o::ITensor, ψ::TensorNetworkState, v⃗, dtype; envs, normalize_tensors = true, apply_kwargs...)
    length(v⃗) == 1 && return simple_update_iTNS(o, ψ, v⃗, dtype; envs, normalize_tensors, apply_kwargs...)
    ψ1, ψ2 = ψ[v⃗[1]], replaceind(ψ[v⃗[3]], commonind(ψ[v⃗[3]], ψ[v⃗[2]]), commonind(ψ[v⃗[2]], ψ[v⃗[1]]))
    envs_v1 = filter(env -> hascommoninds(env, ψ1), envs)
    envs_v2 = filter(env -> hascommoninds(env, ψ2), envs)
    old_cind_dim = dim(commonind(ψ1, ψ2))
    si1 = pseudo_sqrt_inv_sqrt.(envs_v1); si2 = pseudo_sqrt_inv_sqrt.(envs_v2)
    sv1 = commoninds(ψ1, o); sv2 = commoninds(ψ2, o); cind = commonind(ψ1, ψ2)
    for m in first.(si1); ψ1 = ψ1 * m; end
    for m in first.(si2); ψ2 = ψ2 * m; end
    Q1, R1 = cholqr3(ψ1, [sv1..., cind]); ψ1 = nothing
    Q2, R2 = cholqr3(ψ2, [sv2..., cind]); ψ2 = nothing
    r1 = commoninds(Q1, R1)
    oR = ITensors.apply(o, R1 * R2)
    singular_values! = Ref(ITensor())
    R1n, R2n, spec = factorize_svd(oR, unioninds(r1, sv1); ortho = "none", singular_values!, apply_kwargs...)
    err = spec.truncerr; s_values = singular_values![]
    for m in last.(si1); Q1 = Q1 * dag(m); end
    for m in last.(si2); Q2 = Q2 * dag(m); end
    ncind = commonind(R1n, R2n); new_cind = Index(dim(ncind), "Link")
    middle_tensor = adapt(dtype)(ITensors.denseblocks(ITensors.delta(ncind, new_cind)))
    updated_tensors = [Q1 * R1n, middle_tensor, ITensors.replaceind(Q2 * R2n, ncind, new_cind)]
    if normalize_tensors
        s_values = normalize(s_values)
        updated_tensors = ITensor[t / norm(t) for t in updated_tensors]
    end
    return noprime.(updated_tensors), s_values, err, old_cind_dim, dim(ncind)
end

function apply_gate_iTNS_cq!(gate, ψ_bpc::BeliefPropagationCache, v⃗, dtype; kwargs...)
    length(v⃗) == 1 && return apply_gate_iTNS!(gate, ψ_bpc, v⃗, dtype; kwargs...)
    envs = TensorNetworkQuantumSimulator.incoming_messages(ψ_bpc, v⃗)
    updated_tensors, s_values, err, _, _ = simple_update_iTNS_cq(gate, network(ψ_bpc), v⃗, dtype; envs = envs, kwargs...)
    for (i, v) in enumerate(v⃗); setindex_preserve!(ψ_bpc, updated_tensors[i], v); end
    v1, v2, v3 = v⃗
    e1, e2 = NamedEdge(v1 => v2), NamedEdge(v2 => v3)
    ind2 = commonind(s_values, first(updated_tensors))
    s_values = replaceinds(denseblocks(s_values), inds(s_values), [ind2, ind2'])
    setmessage!(ψ_bpc, e1, dag(s_values)); setmessage!(ψ_bpc, reverse(e1), s_values)
    ind3 = commonind(updated_tensors[2], last(updated_tensors))
    s_values = replaceinds(s_values, [ind2, ind2'], [ind3, ind3'])
    setmessage!(ψ_bpc, e2, dag(s_values)); setmessage!(ψ_bpc, reverse(e2), s_values)
    return ψ_bpc
end
