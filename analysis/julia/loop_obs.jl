# First-order loop (hexagon) correction to a single-site observable of the two-site thermal iTNS.
# With BP messages and vertex norms normalized (rescale!), the hexagon weight L = loop_weight(ρ_bpc, s) ≈ 1 + W, and the
# same contraction with O inserted on one triangle of the hexagon, L_O, has BP value ⟨O⟩_BP. To first order in the loop
# expansion (three hexagons through each triangle):  ⟨O⟩_LC = ⟨O⟩_BP + 3 (L_O − ⟨O⟩_BP L).
# Used by fresh.jl when LCMAG=1 to store the loop-corrected magnetization as an expectation value within each run.
# CAVEAT (2026-12-07, D = 128 runs): this inserts O only on the loop itself and keeps the BP messages fixed, so it is not the field
# derivative of the loop-corrected free energy. On the m_z = 1/2 plateau it leaves a temperature-independent offset of ~6e-4 in m_z
# (m_z > 1/2 at h = 2.35), whereas (2/beta) dDelta/dh vanishes as 1/beta. The paper figures use the free-energy derivative (fig4_a.py).

# norm factors of triangle v with Z inserted on its physical spin i (ancillas and the other spins traced)
function z_factors(ρ, s, v, i, dtype)
    tnv = ρ[v]; tnv_dag = dag(prime(tnv))
    traced = [s[v][k] for k in 1:6 if k != i]
    tnv_dag = replaceinds(tnv_dag, prime.(traced), traced)
    return ITensor[tnv, tnv_dag, adapt(dtype)(ITensors.op("Z", s[v][i]))]
end

# BP value of a vertex with the given norm factors: contraction with its three incoming messages
function bp_local(ρ_bpc, v, factors)
    ms = [message(ρ_bpc, NamedEdge(vm => v)) for vm in ((2,1), (2,2), (2,3))]
    ts = [factors; ms]
    return contract(ts; sequence = TNQS.contraction_sequence(ts; alg = "optimal"))[]
end

# hexagon weight, optionally with the norm factors of triangle `vins` replaced by `fac` in the first bridge
function loop_weight_ins(ρ_bpc, s; vins = nothing, fac = nothing)
    dtype = datatype(ρ_bpc); ρ = network(ρ_bpc)
    v1, v2 = (1,1), (3,1)
    kw = (; alg = "optimal")
    nf(v, k) = (k == 1 && v == vins) ? fac : norm_factors(ρ, v)
    bridges = ITensor[]
    for (k, (vm, e1, e2)) in enumerate((((2,1), (2,3) => (1,1), (2,2) => (3,1)),
                                         ((2,2), (2,1) => (1,1), (2,3) => (3,1)),
                                         ((2,3), (2,2) => (1,1), (2,1) => (3,1))))
        ts = [nf(v1, k); nf(v2, k); norm_factors(ρ, vm); [message(ρ_bpc, NamedEdge(e1)), message(ρ_bpc, NamedEdge(e2))]]
        push!(bridges, contract(ts; sequence = TNQS.contraction_sequence(ts; kw...)))
    end
    ds = [ITensors.denseblocks(ITensors.delta(inds(ρ[vm]))) for vm in [(2,1), (2,2), (2,3)]]
    ds = adapt(dtype).(vcat(ds, dag.(prime.(ds))))
    ts = [bridges; ds]
    return contract(ts; sequence = TNQS.contraction_sequence(ts; kw...))[]
end

# loop-corrected magnetization per spin, ⟨Z⟩ averaged over the six spins of the cell (same convention as energy())
function loop_corrected_mag(ρ_bpc, s)
    dtype = datatype(ρ_bpc); ρ = network(ρ_bpc)
    L = real(loop_weight_ins(ρ_bpc, s))
    zbp, zlc = 0.0, 0.0
    for v in ((1,1), (3,1))
        nv = real(bp_local(ρ_bpc, v, norm_factors(ρ, v)))
        for i in 1:3
            fac = z_factors(ρ, s, v, i, dtype)
            zb = real(bp_local(ρ_bpc, v, fac)) / nv
            LO = real(loop_weight_ins(ρ_bpc, s; vins = v, fac = fac)) / nv
            zbp += zb; zlc += zb + 3 * (LO - zb * L)
        end
    end
    return zbp / 6, zlc / 6, L
end
