using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: pseudo_sqrt_inv_sqrt, setmessage!, setindex_preserve!, update
using Graphs: add_vertex!, add_edge!
using ITensors: hascommoninds, unioninds, factorize_svd, dim, map_diag!, denseblocks, ITensor, Index, ITensors, commoninds, qr, uniqueinds, dag, prime, noprime, commonind, norm,
    replaceind, contract, replaceinds, inds, @OpName_str, @SiteType_str, op, noncommoninds, uniqueinds, combinedind, swapinds, delta
using Dictionaries: Dictionary
using NamedGraphs: NamedEdge, src, dst

const TNQS = TensorNetworkQuantumSimulator

using Combinatorics: permutations
using JLD2
using NPZ
using Random
using CUDA
using Adapt: adapt
using Statistics: mean

function ITensors.op(::OpName"sisj", ::SiteType"S=1/2", s1::Index, s2::Index)
    return 1/4*(op("X", s1) * op("X", s2) + op("Y",s1) * op("Y", s2) + op("Z", s1) * op("Z", s2))
end

function unit_cell()
    g = named_grid((6,1); periodic = true)
    g = add_edge!(g, NamedEdge((1,1) => (4,1)))
    g = add_edge!(g, NamedEdge((2,1) => (5,1)))
    g = add_edge!(g, NamedEdge((3,1) => (6,1)))
    return g
end

function n_s_gates(s; J = 1)
    n_s_edges = NamedEdge.([(1, 1) => (4, 1), (5, 1) => (6, 1), (2, 1) => (3, 1)])
    gates = ITensor[]
    for e in n_s_edges
        s_src_v2, s_src_v3 = s[src(e)][2], s[src(e)][3]
        s_dst_v2, s_dst_v3 = s[dst(e)][2], s[dst(e)][3]
        total_inds = [s_src_v2, s_src_v3, s_dst_v2, s_dst_v3]
        h = ITensor(0.0, [total_inds; prime.(total_inds)])
        pairs = [(s_src_v2, s_dst_v2), (s_src_v3, s_dst_v3), (s_src_v2, s_dst_v3), (s_src_v3, s_dst_v2)]
        for (ind1, ind2) in pairs
            g = ITensors.op("sisj", ind1, ind2)
            g = g * reduce(*, [ITensors.op("I", s_ind) for s_ind in setdiff(total_inds, [ind1, ind2])])
            h += g
        end
        push!(gates, h)
    end
    return gates
end

function ne_sw_gates(s; J = 1)
    ne_sw_edges = NamedEdge.([(2, 1) => (5, 1), (6, 1) => (1, 1), (4, 1) => (3, 1)])
    gates = ITensor[]
    for e in ne_sw_edges
        s_src_v1, s_src_v3 = s[src(e)][1], s[src(e)][3]
        s_dst_v2, s_dst_v1 = s[dst(e)][2], s[dst(e)][1]
        total_inds = [s_src_v1, s_src_v3, s_dst_v2, s_dst_v1]
        h = ITensor(0.0, [total_inds; prime.(total_inds)])
        pairs = [(s_src_v1, s_dst_v1), (s_src_v1, s_dst_v2), (s_src_v3, s_dst_v2), (s_src_v3, s_dst_v1)]
        for (ind1, ind2) in pairs
            g = ITensors.op("sisj", ind1, ind2)
            g = g * reduce(*, [ITensors.op("I", s_ind) for s_ind in setdiff(total_inds, [ind1, ind2])])
            h += g
        end
        push!(gates, h)
    end
    return gates
end

function nw_se_gates(s; J = 1)
    nw_se_edges =  NamedEdge.([(5, 1) => (4, 1), (1, 1) => (2, 1), (3, 1) => (6, 1)])
    gates = ITensor[]
    for e in nw_se_edges
        s_src_v1, s_src_v3 = s[src(e)][1], s[src(e)][3]
        s_dst_v2, s_dst_v1 = s[dst(e)][2], s[dst(e)][1]
        total_inds = [s_src_v1, s_src_v3, s_dst_v2, s_dst_v1]
        h = ITensor(0.0, [total_inds; prime.(total_inds)])
        pairs = [(s_src_v1, s_dst_v1), (s_src_v1, s_dst_v2), (s_src_v3, s_dst_v2), (s_src_v3, s_dst_v1)]
        for (ind1, ind2) in pairs
            g = ITensors.op("sisj", ind1, ind2)
            g = g * reduce(*, [ITensors.op("I", s_ind) for s_ind in setdiff(total_inds, [ind1, ind2])])
            h += g
        end
        push!(gates, h)
    end
    return gates
end


function fast_rdm(s, t_bpc::BeliefPropagationCache, vs, dtype)
    t = network(t_bpc)
    ms = TensorNetworkQuantumSimulator.incoming_messages(t_bpc, vs)
    local_ket_factors = reduce(vcat, [t[v] for v in vs])
    local_bra_factors = reduce(vcat, [replaceinds(dag(prime(t[v])), [s[v][i]' for i in 4:6], [s[v][i] for i in 4:6]) for v in vs])
    tensors = [ms; local_ket_factors; local_bra_factors]
    seq = TensorNetworkQuantumSimulator.contraction_sequence(tensors; alg = "optimal")
    return ITensors.contract(tensors; sequence = seq)
end

function local_mags_local_bond_es(s, t_bpc)
    szs = []
    bond_es =[]
    dtype = datatype(t_bpc)
    for v in vertices(graph(t_bpc))
        ρ = fast_rdm(s, t_bpc, [v], dtype)
        ρ = ρ / ITensors.tr(ρ)
        for ind in s[v][1:3]
            sz = ITensors.tr(ρ * adapt(dtype)(ITensors.op("Z", ind)))
            push!(szs, sz)
        end

        for (s1, s2) in [(s[v][1], s[v][2]), (s[v][1], s[v][3]), (s[v][2], s[v][3])]
            e = ITensors.tr(ρ * adapt(dtype)(ITensors.op("sisj", s1, s2)))
            push!(bond_es, e)
        end
    end
    return szs, bond_es
end

function external_bond_es(s, t_bpc, gs_n_s, gs_nw_se, gs_ne_sw)
    ne_sw_edges = NamedEdge.([(2, 1) => (5, 1), (6, 1) => (1, 1), (4, 1) => (3, 1)])
    nw_se_edges =  NamedEdge.([(5, 1) => (4, 1), (1, 1) => (2, 1), (3, 1) => (6, 1)])
    n_s_edges = NamedEdge.([(1, 1) => (4, 1), (5, 1) => (6, 1), (2, 1) => (3, 1)])
    bond_es =[]
    dtype = datatype(t_bpc)

    for (e,g) in zip(ne_sw_edges, gs_ne_sw)
        ρ = fast_rdm(s, t_bpc, [src(e), dst(e)], dtype)
        ρ = ρ / ITensors.tr(ρ)
        e = ITensors.tr(ρ * g)
        push!(bond_es, e)
    end

    for (e,g) in zip(nw_se_edges, gs_nw_se)
        ρ = fast_rdm(s, t_bpc, [src(e), dst(e)], dtype)
        ρ = ρ / ITensors.tr(ρ)
        e = ITensors.tr(ρ * g)
        push!(bond_es, e)
    end

    for (e,g) in zip(n_s_edges, gs_n_s)
        ρ = fast_rdm(s, t_bpc, [src(e), dst(e)], dtype)
        ρ = ρ / ITensors.tr(ρ)
        e = ITensors.tr(ρ * g)
        push!(bond_es, e)
    end

    return bond_es
end


