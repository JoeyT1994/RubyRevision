using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: pseudo_sqrt_inv_sqrt, setmessage!, setindex_preserve!, update, norm_factors
using Graphs: add_vertex!, add_edge!
using ITensors: hascommoninds, unioninds, factorize_svd, dim, map_diag!, denseblocks, ITensor, Index, ITensors, commoninds, qr, uniqueinds, dag, prime, noprime, commonind, norm,
    replaceind, contract, replaceinds, inds, @OpName_str, @SiteType_str, op, noncommoninds, uniqueinds, combinedind, swapinds, delta
using Dictionaries: Dictionary
using NamedGraphs: NamedEdge
using Arpack
const TNQS = TensorNetworkQuantumSimulator

using Combinatorics: permutations
using JLD2
using NPZ
using Random
using CUDA
using Adapt: adapt
using KrylovKit

function simple_update_iTNS(
    o::ITensor, ψ::TensorNetworkState, v⃗, dtype; envs, normalize_tensors = true, apply_kwargs...
)
    if length(v⃗) == 1
        updated_tensors = ITensor[ITensors.apply(o, ψ[first(v⃗)])]
        s_values, err = nothing, 0
        old_cind_dim, new_cind_dim = 1,1
    else
        ψ1, ψ2 = ψ[v⃗[1]], replaceind(ψ[v⃗[3]], commonind(ψ[v⃗[3]], ψ[v⃗[2]]), commonind(ψ[v⃗[2]], ψ[v⃗[1]]))
        envs_v1 = filter(env -> hascommoninds(env, ψ1), envs)
        envs_v2 = filter(env -> hascommoninds(env, ψ2), envs)
        @assert all(ndims(env) == 2 for env in vcat(envs_v1, envs_v2))
        old_cind_dim = dim(commonind(ψ1, ψ2))
        sqrt_inv_sqrt_envs_v1 = pseudo_sqrt_inv_sqrt.(envs_v1)
        sqrt_inv_sqrt_envs_v2 = pseudo_sqrt_inv_sqrt.(envs_v2)
        sqrt_envs_v1, inv_sqrt_envs_v1 = first.(sqrt_inv_sqrt_envs_v1), last.(sqrt_inv_sqrt_envs_v1)
        sqrt_envs_v2, inv_sqrt_envs_v2 = first.(sqrt_inv_sqrt_envs_v2), last.(sqrt_inv_sqrt_envs_v2)

        sᵥ₁ = commoninds(ψ1, o)
        sᵥ₂ = commoninds(ψ2, o)

        for sqrt_m in sqrt_envs_v1
            ψ1 = ψ1 * sqrt_m
        end

        for sqrt_m in sqrt_envs_v2
            ψ2 = ψ2 * sqrt_m
        end

        Qᵥ₁, Rᵥ₁ = qr(ψ1, uniqueinds(uniqueinds(ψ1, ψ2), sᵥ₁))
        Qᵥ₂, Rᵥ₂ = qr(ψ2, uniqueinds(uniqueinds(ψ2, ψ1), sᵥ₂))
        rᵥ₁ = commoninds(Qᵥ₁, Rᵥ₁)
        oR = ITensors.apply(o, Rᵥ₁ * Rᵥ₂)
        singular_values! = Ref(ITensor())
        Rᵥ₁, Rᵥ₂, spec = factorize_svd(
            oR,
            unioninds(rᵥ₁, sᵥ₁);
            ortho = "none",
            singular_values!,
            apply_kwargs...,
        )
        err = spec.truncerr
        s_values = singular_values![]
        for inv_sqrt_m in inv_sqrt_envs_v1
            Qᵥ₁ = Qᵥ₁ * dag(inv_sqrt_m)
        end

        for inv_sqrt_m in inv_sqrt_envs_v2
            Qᵥ₂ = Qᵥ₂ * dag(inv_sqrt_m)
        end

        cind = commonind(Rᵥ₁, Rᵥ₂)
        new_cind_dim = dim(cind)
        new_cind = Index(new_cind_dim, "Link")
        middle_tensor = adapt(dtype)(ITensors.denseblocks(ITensors.delta(cind, new_cind)))
        updated_tensors = [Qᵥ₁ * Rᵥ₁, middle_tensor, ITensors.replaceind(Qᵥ₂ * Rᵥ₂, cind, new_cind)]
        if normalize_tensors
            s_values = normalize(s_values)
        end
    end

    if normalize_tensors
        updated_tensors = ITensor[ψᵥ / norm(ψᵥ) for ψᵥ in updated_tensors]
    end

    return noprime.(updated_tensors), s_values, err, old_cind_dim, new_cind_dim
end

function apply_gate_iTNS!(gate, ψ_bpc::BeliefPropagationCache, v⃗, dtype; kwargs...)
    envs = TensorNetworkQuantumSimulator.incoming_messages(ψ_bpc, v⃗)
    updated_tensors, s_values, err, old_cind_dim, new_cind_dim = simple_update_iTNS(
        gate, network(ψ_bpc), v⃗, dtype; envs = envs, kwargs...
    )

    for (i, v) in enumerate(v⃗)
        setindex_preserve!(ψ_bpc, updated_tensors[i], v)
    end

    if length(v⃗) == 3
        v1, v2, v3 = v⃗
        e1, e2 = NamedEdge(v1 => v2), NamedEdge(v2 => v3)

        ind2 = commonind(s_values, first(updated_tensors))
        s_values = replaceinds(denseblocks(s_values), inds(s_values), [ind2, ind2'])
        setmessage!(ψ_bpc, e1, dag(s_values))
        setmessage!(ψ_bpc, reverse(e1), s_values)

        ind3 = commonind(updated_tensors[2], last(updated_tensors))
        s_values = replaceinds(s_values, [ind2, ind2'], [ind3, ind3'])
        setmessage!(ψ_bpc, e2, dag(s_values))
        setmessage!(ψ_bpc, reverse(e2), s_values)
    end

    return ψ_bpc
end

function unit_cell(z::Int)
    g = NamedGraph()
    # unit-cell sites with physical legs
    add_vertex!(g, (1,1))
    add_vertex!(g, (3,1))  
    for i in 1:z # dummy link-vertices
        add_vertex!(g, (2,i))
    end
    
    # add edges 
    for i in 1:z 
        add_edge!(g, (1,1), (2,i))
        add_edge!(g, (3,1), (2,i))
    end  
    return g 
end


function ITensors.op(::OpName"sisj", ::SiteType"S=1/2", s1::Index, s2::Index)
    return 1/4*(op("X", s1) * op("X", s2) + op("Y",s1) * op("Y", s2) + op("Z", s1) * op("Z", s2))
end

function energy(ψ_bpc::BeliefPropagationCache, sinds, Jt, Jh, Jd, h; kwargs...)
    v1, v2 =(1,1), (3,1)
    A1ind, A2ind, A3ind = sinds[(1,1)][1:3]
    B1ind, B2ind, B3ind = sinds[(3,1)][1:3]
    dtype = datatype(ψ_bpc)
    #Field 

    ρ = thermal_rdm(ψ_bpc, sinds, [(1,1), (2,1), (3,1)]; kwargs...)
    tr_r = ITensors.tr(ρ)
    sz_a = reduce(+, [ITensors.tr(ρ*adapt(dtype)(ITensors.op("Z", sinds[v1][i])))[] for i in 1:3]) / tr_r
    sz_b = reduce(+, [ITensors.tr(ρ*adapt(dtype)(ITensors.op("Z", sinds[v2][i])))[] for i in 1:3]) / tr_r
    mag = (sz_a + sz_b) / 6
    e = h * (sz_a + sz_b) / 2

    #SE-NW
    Jt_pairs = [(A1ind, A2ind), (A2ind, A3ind), (A1ind, A3ind), (B1ind, B2ind), (B2ind, B3ind), (B1ind, B3ind)]
    Jh_pairs = [(A2ind, B2ind), (A3ind, B1ind)]
    Jd_pairs = [(A3ind, B2ind), (A2ind, B1ind)]
    Jt_terms = reduce(vcat, [ITensors.op("sisj", i, j) for (i,j) in Jt_pairs])
    Jh_terms = reduce(vcat, [ITensors.op("sisj", i, j) for (i,j) in Jh_pairs])
    Jd_terms = reduce(vcat, [ITensors.op("sisj", i, j) for (i,j) in Jd_pairs])

    Jt_energy = Jt*reduce(+, [ITensors.tr(ρ*adapt(dtype)(Jt_term)) for Jt_term in Jt_terms])  / tr_r
    Jh_energy = Jh*reduce(+, [ITensors.tr(ρ*adapt(dtype)(Jh_term)) for Jh_term in Jh_terms])  / tr_r
    Jd_energy = Jd*reduce(+, [ITensors.tr(ρ*adapt(dtype)(Jd_term)) for Jd_term in Jd_terms])  / tr_r

    e += Jt_energy + Jh_energy + Jd_energy

    #SW-NE
    ρ = thermal_rdm(ψ_bpc, sinds, [(1,1), (2,2), (3,1)]; kwargs...)
    tr_r = ITensors.tr(ρ)
    Jh_pairs = [(A1ind, B1ind), (A2ind, B3ind)]
    Jd_pairs = [(A2ind, B1ind), (A1ind, B3ind)]
    Jh_terms = reduce(vcat, [ITensors.op("sisj", i, j) for (i,j) in Jh_pairs])
    Jd_terms = reduce(vcat, [ITensors.op("sisj", i, j) for (i,j) in Jd_pairs])

    Jh_energy = Jh*reduce(+, [ITensors.tr(ρ*adapt(dtype)(Jh_term)) for Jh_term in Jh_terms])  / tr_r
    Jd_energy = Jd*reduce(+, [ITensors.tr(ρ*adapt(dtype)(Jd_term)) for Jd_term in Jd_terms])  / tr_r

    e += Jh_energy + Jd_energy

    #N-S
    ρ = thermal_rdm(ψ_bpc, sinds, [(1,1), (2,3), (3,1)]; kwargs...)
    tr_r = ITensors.tr(ρ)
    Jh_pairs = [(A1ind, B2ind), (A3ind, B3ind)]
    Jd_pairs = [(A1ind, B3ind), (A3ind, B2ind)]
    Jh_terms = reduce(vcat, [ITensors.op("sisj", i, j) for (i,j) in Jh_pairs])
    Jd_terms = reduce(vcat, [ITensors.op("sisj", i, j) for (i,j) in Jd_pairs])

    Jh_energy = Jh*reduce(+, [ITensors.tr(ρ*adapt(dtype)(Jh_term)) for Jh_term in Jh_terms])  / tr_r
    Jd_energy = Jd*reduce(+, [ITensors.tr(ρ*adapt(dtype)(Jd_term)) for Jd_term in Jd_terms])  / tr_r

    e += Jh_energy + Jd_energy

    return e / (6), mag
end

function thermal_rdm(t_bpc::BeliefPropagationCache, s, verts::Vector; alg = "bp", R::Int = 1)
    vm = only(intersect(verts, [(2,1), (2,2), (2,3)]))
    if alg == "bp"
        t = reduced_density_matrix(t_bpc, verts; normalize = false)
    elseif alg == "lc"
        t = loop_corrected_rdm(t_bpc, s)
    else
        t = ctmrg_rdm(t_bpc, R, vm)
    end
    dtype = datatype(t_bpc)
    #Trace out some of the inds (we wont need them so just get rid so it looks like pure state code) 
    t = (1,1) ∉ verts ? t : t * adapt(dtype)(reduce(*, [delta(s[(1,1)][i], s[(1,1)][i]') for i in 4:6]))
    t = (3,1) ∉ verts ? t : t * adapt(dtype)(reduce(*, [delta(s[(3,1)][i], s[(3,1)][i]') for i in 4:6]))
    return t
end

function ctmrg_rdm(ψ_bpc::BeliefPropagationCache, R::Integer, vm)
    ψ1, ψm, ψ2 = network(ψ_bpc)[(1,1)], network(ψ_bpc)[vm], network(ψ_bpc)[(3,1)]
    ψ1dag, ψmdag, ψ2dag = noprime(prime(dag(ψ1)), tags = "S=1/2"), prime(dag(ψm)), noprime(prime(dag(ψ2)), tags = "S=1/2")
    vm1, vm2 = setdiff([(2,1), (2,2), (2,3)], [vm])  
    north_ind, south_ind = only(TN.virtualinds(ψ_bpc, NamedEdge((1,1) => vm1))),  only(TN.virtualinds(ψ_bpc, NamedEdge((3,1) => vm1)))
    east_ind, west_ind = only(TN.virtualinds(ψ_bpc, NamedEdge((1,1) => vm2))), only(TN.virtualinds(ψ_bpc, NamedEdge((3,1) => vm2)))
    north_inds, south_inds, east_inds, west_inds = [north_ind, north_ind'], [south_ind, south_ind'], [east_ind, east_ind'], [west_ind, west_ind']
    niters = 100
    ρ_ctmrg = CTMRG_TNS([ ψ1, ψm, ψ2, ψ1dag, ψmdag, ψ2dag], [north_inds, east_inds, south_inds, west_inds], R)
    ρ_ctmrg = update(ρ_ctmrg, niters; maxdim = R, verbose=  true, cutoff = 1e-12)
    return contract(ρ_ctmrg; square_C1_C3 = true, centre_tensors = [ ψ1, ψm, ψ2, prime(dag(ψ1)), prime(dag(ψm)), prime(dag(ψ2))])
end

function se_nw_gate(sinds, Jt, Jh, Jd, dbeta)
    A1ind, A2ind, A3ind = sinds[(1,1)][1:3]
    B1ind, B2ind, B3ind = sinds[(3,1)][1:3]
    g1 = Jh*ITensors.op("sisj", A2ind, B2ind)
    g1 = g1 * ITensors.op("I", A3ind)*ITensors.op("I", B1ind)

    g2 = Jh*ITensors.op("sisj", A3ind, B1ind)
    g2 = g2 * ITensors.op("I", A2ind)*ITensors.op("I", B2ind)

    g3 = Jd*ITensors.op("sisj", A3ind, B2ind)
    g3 = g3 * ITensors.op("I", A2ind)*ITensors.op("I", B1ind)

    g4 = Jd*ITensors.op("sisj", A2ind, B1ind)
    g4 = g4 * ITensors.op("I", A3ind)*ITensors.op("I", B2ind)

    g = g1 + g2 + g3 +  g4
    return ITensors.exp(- 0.5 * dbeta * g)
end

function sw_ne_gate(sinds, Jt, Jh, Jd, dbeta)
    A1ind, A2ind, A3ind = sinds[(1,1)][1:3]
    B1ind, B2ind, B3ind = sinds[(3,1)][1:3]
    g1 = Jh*ITensors.op("sisj", A1ind, B1ind)
    g1 = g1 * ITensors.op("I", A2ind)*ITensors.op("I", B3ind)

    g2 = Jh*ITensors.op("sisj", A2ind, B3ind)
    g2 = g2 * ITensors.op("I", A1ind)*ITensors.op("I", B1ind)

    g3 = Jd*ITensors.op("sisj", A1ind, B3ind)
    g3 = g3 * ITensors.op("I", A2ind)*ITensors.op("I", B1ind)

    g4 = Jd*ITensors.op("sisj", A2ind, B1ind)
    g4 = g4 * ITensors.op("I", A1ind)*ITensors.op("I", B3ind)

    g = g1 + g2 + g3 +  g4
    return ITensors.exp(- 0.5 * dbeta * g)
end

function n_s_gate(sinds, Jt, Jh, Jd, dbeta)
    A1ind, A2ind, A3ind = sinds[(1,1)][1:3]
    B1ind, B2ind, B3ind = sinds[(3,1)][1:3]
    g1 = Jh*ITensors.op("sisj", A1ind, B2ind)
    g1 = g1 * ITensors.op("I", A3ind)*ITensors.op("I", B3ind)

    g2 = Jh*ITensors.op("sisj", A3ind, B3ind)
    g2 = g2 * ITensors.op("I", A1ind)*ITensors.op("I", B2ind)

    g3 = Jd*ITensors.op("sisj", A1ind, B3ind)
    g3 = g3 * ITensors.op("I", A3ind)*ITensors.op("I", B2ind)

    g4 = Jd*ITensors.op("sisj", A3ind, B2ind)
    g4 = g4 * ITensors.op("I", A1ind)*ITensors.op("I", B3ind)

    g = g1 + g2 + g3 +  g4
    return ITensors.exp(- 0.5 * dbeta * g)
end

function ITensors.op(::OpName"Y+", ::SiteType"S=1/2")
    return [0 1; -1 0]
end

function loop_weight(ρ_bpc, s)
    dtype = datatype(ρ_bpc)
    ρ = network(ρ_bpc)
    v1, v2=  (1,1), (3,1)
    contraction_sequence_kwargs = (; alg = "optimal")

    vm = (2,1)
    m1, m2 = message(ρ_bpc, NamedEdge((2,3) => (1,1))), message(ρ_bpc, NamedEdge((2,2) => (3,1)))
    ts = [norm_factors(ρ, v1); norm_factors(ρ, v2); norm_factors(ρ, vm); [m1,m2]]
    contraction_seq = TNQS.contraction_sequence(ts; contraction_sequence_kwargs...)
    A1 = contract(ts; sequence = contraction_seq)
    i, j = virtualind(ρ, NamedEdge((2,2) => (1,1))), virtualind(ρ, NamedEdge((2,3) => (3,1)))
    #A1_mat = matricize(A1, [i, i'], [j, j'])

    vm = (2,2)
    m1, m2 = message(ρ_bpc, NamedEdge((2,1) => (1,1))), message(ρ_bpc, NamedEdge((2,3) => (3,1)))
    ts = [norm_factors(ρ, v1); norm_factors(ρ, v2); norm_factors(ρ, vm); [m1,m2]]
    contraction_seq = TNQS.contraction_sequence(ts; contraction_sequence_kwargs...)
    A2 = contract(ts; sequence = contraction_seq)

    i, j = virtualind(ρ, NamedEdge((2,3) => (1,1))), virtualind(ρ, NamedEdge((2,1) => (3,1)))
    #A2_mat = matricize(A2, [i, i'], [j, j'])

    vm = (2,3)
    m1, m2 = message(ρ_bpc, NamedEdge((2,2) => (1,1))), message(ρ_bpc, NamedEdge((2,1) => (3,1)))
    ts = [norm_factors(ρ, v1); norm_factors(ρ, v2); norm_factors(ρ, vm); [m1,m2]]
    contraction_seq = TNQS.contraction_sequence(ts; contraction_sequence_kwargs...)
    A3 = contract(ts; sequence = contraction_seq)

    i, j = virtualind(ρ, NamedEdge((2,1) => (1,1))), virtualind(ρ, NamedEdge((2,2) => (3,1)))
    #A3_mat = matricize(A3, [i, i'], [j, j'])

    ds = [ITensors.denseblocks(ITensors.delta(inds(ρ[vm]))) for vm in [(2,1), (2,2), (2,3)]]
    ds= adapt(dtype).(vcat(ds, dag.(prime.(ds))))
    ts = [[A1,A2,A3]; ds]
    contraction_seq = TNQS.contraction_sequence(ts; contraction_sequence_kwargs...)

    out = contract(ts; sequence = contraction_seq)[]

    return out
end

function matricize(a::ITensor, row_inds, col_inds)
    row_combiner, col_combiner = ITensors.combiner(row_inds),ITensors.combiner(col_inds)
    return ITensors.array((a*row_combiner) * col_combiner) 
end

function correlation_length(T::AbstractArray)
    Ds, _ = KrylovKit.eigsolve(T, 4, :LM)
    Ds =  reverse(sort(real.(Ds)))
    ξ = -1/log(Ds[2]/Ds[1])
    return ξ
end

