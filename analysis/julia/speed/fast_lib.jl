# Faster bond-gate update for the two-site ruby iTNS on GPU.
# Same algorithm as simple_update_iTNS (ruby_functions.jl); only the linear algebra changes:
#  * the QR of each site tensor is replaced by a Gram ("Cholesky-QR") factorization: G = X†X is formed with one GEMM and
#    diagonalized in Float64, R = Λ^{1/2} U†. The explicit Q is never formed: the updated tensor is X R⁺ R_new, one GEMM.
#    Eigenvalues below 1e-14 λ_max (Float64) are dropped, i.e. directions with σ < 1e-7 σ_max, at the Float32 noise level.
#  * contractions use cuTENSOR when it is loaded (stacked environment speed/cutensor_env, see run_fast.sh).
using LinearAlgebra: Hermitian, eigen

"""R and R⁺ of the matrix X = ψ with column indices `cinds` (all other indices are rows), from the Gram matrix in Float64."""
function gram_r(ψ::ITensor, cinds; rtol = 1e-14)
    T = eltype(ψ)
    cp = prime.(cinds, 7)
    G = ψ * replaceinds(dag(ψ), cinds, cp)                      # ψ is passed in Float64                      # (cinds, cp), one GEMM over the row indices
    C = ITensors.combiner(cinds...); Cp = ITensors.combiner(cp...)
    Gm = ITensors.array(C * G * Cp, combinedind(C), combinedind(Cp))
    Gm = Float64.(Gm); Gm = (Gm + Gm') / 2
    F = eigen(Hermitian(Gm))
    λ, U = F.values, F.vectors
    keep = findall(>(rtol * maximum(λ)), λ)
    λ, U = λ[keep], U[:, keep]
    r = Index(length(keep), "Rgram")
    Rm = sqrt.(λ) .* U'                                          # r × n
    Pm = U ./ sqrt.(λ)'                                          # n × r (kept in Float64)
    R = ITensors.itensor(Rm, r, combinedind(C)) * dag(C)        # (r, cinds)
    Rplus = ITensors.itensor(Pm, combinedind(Cp), r) * dag(Cp)  # (cp, r)
    return R, Rplus, r, cp
end

function simple_update_iTNS_fast(o::ITensor, ψ::TensorNetworkState, v⃗, dtype; envs, normalize_tensors = true, apply_kwargs...)
    length(v⃗) == 1 && return simple_update_iTNS(o, ψ, v⃗, dtype; envs, normalize_tensors, apply_kwargs...)
    ψ1, ψ2 = ψ[v⃗[1]], replaceind(ψ[v⃗[3]], commonind(ψ[v⃗[3]], ψ[v⃗[2]]), commonind(ψ[v⃗[2]], ψ[v⃗[1]]))
    envs_v1 = filter(env -> hascommoninds(env, ψ1), envs)
    envs_v2 = filter(env -> hascommoninds(env, ψ2), envs)
    old_cind_dim = dim(commonind(ψ1, ψ2))
    si1 = pseudo_sqrt_inv_sqrt.(envs_v1); si2 = pseudo_sqrt_inv_sqrt.(envs_v2)
    for m in first.(si1); ψ1 = ψ1 * m; end
    for m in first.(si2); ψ2 = ψ2 * m; end
    sv1 = commoninds(ψ1, o); sv2 = commoninds(ψ2, o)
    cind = commonind(ψ1, ψ2)
    c1 = [sv1..., cind]; c2 = [sv2..., cind]
    T = eltype(ψ1); d64 = CuArray{Float64}
    X1 = adapt(d64)(ψ1); X2 = adapt(d64)(ψ2)
    R1, P1, r1, cp1 = gram_r(X1, c1)
    R2, P2, r2, cp2 = gram_r(X2, c2)
    R1 = adapt(CuArray{T})(R1); R2 = adapt(CuArray{T})(R2)
    oR = ITensors.apply(o, R1 * R2)
    singular_values! = Ref(ITensor())
    R1n, R2n, spec = factorize_svd(oR, unioninds(r1, sv1); ortho = "none", singular_values!, apply_kwargs...)
    err = spec.truncerr; s_values = singular_values![]
    # updated tensors X R⁺ R_new, then remove the environment square roots
    W1 = P1 * adapt(d64)(R1n); W2 = P2 * adapt(d64)(R2n)
    A1 = adapt(CuArray{T})(replaceinds(X1, c1, cp1) * W1)
    A2 = adapt(CuArray{T})(replaceinds(X2, c2, cp2) * W2)
    for m in last.(si1); A1 = A1 * dag(m); end
    for m in last.(si2); A2 = A2 * dag(m); end
    ncind = commonind(R1n, R2n)
    new_cind = Index(dim(ncind), "Link")
    middle_tensor = adapt(dtype)(ITensors.denseblocks(ITensors.delta(ncind, new_cind)))
    updated_tensors = [A1, middle_tensor, ITensors.replaceind(A2, ncind, new_cind)]
    if normalize_tensors
        s_values = normalize(s_values)
        updated_tensors = ITensor[t / norm(t) for t in updated_tensors]
    end
    return noprime.(updated_tensors), s_values, err, old_cind_dim, dim(ncind)
end

function apply_gate_iTNS_fast!(gate, ψ_bpc::BeliefPropagationCache, v⃗, dtype; kwargs...)
    length(v⃗) == 1 && return apply_gate_iTNS!(gate, ψ_bpc, v⃗, dtype; kwargs...)
    envs = TensorNetworkQuantumSimulator.incoming_messages(ψ_bpc, v⃗)
    updated_tensors, s_values, err, _, _ = simple_update_iTNS_fast(gate, network(ψ_bpc), v⃗, dtype; envs = envs, kwargs...)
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
