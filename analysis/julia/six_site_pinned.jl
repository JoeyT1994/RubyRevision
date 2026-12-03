# Order-parameter susceptibility of the simplex crystal of Ref. [7] in the six-site (18-spin) cell.
# H_eps = H + eps * sum_{links in matching} H_link, i.e. the inter-triangle couplings on the three links of one
# columnar (Kekule) dimer covering are multiplied by (1 + eps). Cooling from infinite temperature therefore gives the
# thermal state of H_eps directly. Unit cell, bond-to-spin mapping and measurements from ruby_lattice_ts_code_fullsymm.jl.
#
# usage: julia six_site_pinned.jl <chi> <eps> <hz> <beta_max> <dtau> <tag>
include("six_site_functions.jl")
ITensors.disable_warn_order()
const TNQS_ = TensorNetworkQuantumSimulator
const OUTDIR = "/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/six_site"

const NS = NamedEdge.([(1, 1) => (4, 1), (5, 1) => (6, 1), (2, 1) => (3, 1)])
const NESW = NamedEdge.([(2, 1) => (5, 1), (6, 1) => (1, 1), (4, 1) => (3, 1)])
const NWSE = NamedEdge.([(5, 1) => (4, 1), (1, 1) => (2, 1), (3, 1) => (6, 1)])
const LINKS = [NS; NESW; NWSE]                              # order of the 9 links (= order of external_bond_es)
link_spins(k) = k <= 3 ? ((2, 3), (2, 3)) : ((1, 3), (2, 1))  # (src spins, dst spins) used by each link family

"""All perfect matchings (dimer coverings) of the six-site cell; staggered ones use a single link family."""
function coverings()
    out = Vector{Vector{Int}}()
    for c in Iterators.product(1:9, 1:9, 1:9)
        (c[1] < c[2] < c[3]) || continue
        vs = reduce(vcat, [[src(LINKS[k]), dst(LINKS[k])] for k in c])
        length(unique(vs)) == 6 && push!(out, collect(c))
    end
    staggered = filter(c -> length(unique(cld.(c, 3))) == 1, out)
    columnar = filter(c -> length(unique(cld.(c, 3))) == 3, out)
    return staggered, columnar
end

function link_hamiltonian(s, k)
    e = LINKS[k]; (sa, da) = link_spins(k)
    a1, a2 = s[src(e)][sa[1]], s[src(e)][sa[2]]
    b1, b2 = s[dst(e)][da[1]], s[dst(e)][da[2]]
    inds_ = [a1, a2, b1, b2]
    h = ITensor(0.0, [inds_; prime.(inds_)])
    for (x, y) in ((a1, b1), (a2, b2), (a1, b2), (a2, b1))
        h += ITensors.op("sisj", x, y) * reduce(*, [ITensors.op("I", z) for z in setdiff(inds_, [x, y])])
    end
    return h
end

function vertex_hamiltonian(sv, Jt, hz)
    a, b, c = sv[1], sv[2], sv[3]
    Hv = Jt * (ITensors.op("sisj", a, b) * ITensors.op("I", c) + ITensors.op("sisj", b, c) * ITensors.op("I", a) + ITensors.op("sisj", a, c) * ITensors.op("I", b))
    Hv += hz * 0.5 * (ITensors.op("Z", a) * ITensors.op("I", b) * ITensors.op("I", c) + ITensors.op("I", a) * ITensors.op("Z", b) * ITensors.op("I", c) + ITensors.op("I", a) * ITensors.op("I", b) * ITensors.op("Z", c))
    return Hv
end

function run(chi, ϵ, hz, beta_max, dτ, tag; T = Float32, measure_every = 10)
    staggered, columnar = coverings()
    pattern = first(columnar)
    println("coverings: staggered = $staggered, columnar = $columnar; pinning links $pattern with eps = $ϵ"); flush(stdout)
    g = unit_cell(); vs = collect(vertices(g))
    s = Dictionary(vs, [Index[Index(2, "S=1/2") for _ in 1:6] for v in vs])
    ts = Dictionary(vs, [ITensors.delta(s[v][1], s[v][4]) * ITensors.delta(s[v][2], s[v][5]) * ITensors.delta(s[v][3], s[v][6]) for v in vs])
    t = TensorNetworkState(TensorNetwork(ts, g))
    TNQS_.insert_virtualinds!(t; bond_dimension = 1)
    t_bpc = BeliefPropagationCache(t); t_bpc = TNQS_.update(t_bpc)
    t_bpc = adapt(CuArray{T})(t_bpc); dtype = datatype(t_bpc)
    Jt = 1.0
    Jlink = [k in pattern ? 1.0 + ϵ : 1.0 for k in 1:9]
    hl = [link_hamiltonian(s, k) for k in 1:9]
    V = Dict(v => adapt(dtype)(ITensors.exp(-dτ * vertex_hamiltonian(s[v], Jt, hz))) for v in vs)
    G1 = [adapt(dtype)(ITensors.exp(-dτ * Jlink[k] * hl[k])) for k in 1:9]
    G2 = adapt(dtype)(ITensors.exp(-2dτ * Jlink[9] * hl[9]))
    gs_meas = [adapt(dtype)(hl[k]) for k in 1:9]             # unit-coupling link Hamiltonians for the bond energies
    gv = [[src(LINKS[k]), dst(LINKS[k])] for k in 1:9]
    kw = (; maxdim = chi, cutoff = 1e-12, normalize_tensors = false)
    nsteps = round(Int, beta_max / (4dτ))
    # one symmetric (second-order) step: V(dτ) B1..B8 B9(2dτ) B8..B1 V(dτ), raising β by 4dτ
    layer = ITensor[[V[v] for v in vs]; G1[1:8]; [G2]; G1[8:-1:1]; [V[v] for v in vs]]
    layer_vs = [[[v] for v in vs]; gv[1:8]; [gv[9]]; gv[8:-1:1]; [[v] for v in vs]]
    rescale!(t_bpc)
    log_z = log(2.0)                                         # per spin, infinite temperature
    res = Dict("betas" => Float64[], "es" => Float64[], "mag" => Float64[], "log_zs" => Float64[], "bond_es" => Float64[], "trunc_err" => Float64[], "pattern" => Float64.(pattern), "eps" => [ϵ], "dtau" => [dτ])
    trunc = 0.0
    outfile = joinpath(OUTDIR, "SixSiteChi$(chi)h$(hz)eps$(ϵ)$(tag).npz")
    t0 = time()
    for i in 1:nsteps
        # gates applied as in the two-site code: no BP update between gates, one BP update per step
        for (gte, gv_) in zip(layer, layer_vs)
            t_bpc, err = TNQS_.apply_gate!(gte, t_bpc; v⃗ = gv_, apply_kwargs = kw)
            trunc += err
        end
        t_bpc = first(TNQS_._update(t_bpc; maxiter = 10, tolerance = 1e-6))
        log_z += log(partitionfunction(t_bpc)) / 18
        rescale!(t_bpc)
        if i % measure_every == 0 || i == nsteps
            szs, internal = local_mags_local_bond_es(s, t_bpc)
            ext = external_bond_es(s, t_bpc, gs_meas[1:3], gs_meas[7:9], gs_meas[4:6])
            ext = real.([x[] for x in ext]); internal = real.([x[] for x in internal])
            ext = [ext[7:9]; ext[1:3]; ext[4:6]]                 # external_bond_es order (NESW, NWSE, NS) -> LINKS order (NS, NESW, NWSE)
            e = (sum(internal) + sum(ext)) / 18 + hz * real(sum(x[] for x in szs)) / 36
            push!(res["betas"], 4 * i * dτ); push!(res["es"], e); push!(res["mag"], -real(sum(x[] for x in szs)) / 18)
            push!(res["log_zs"], log_z); append!(res["bond_es"], ext); push!(res["trunc_err"], trunc); trunc = 0.0
            O = sum(ext[pattern]) / 3 - sum(ext[setdiff(1:9, pattern)]) / 6
            println("beta=$(4*i*dτ) e=$e O=$O logZ=$log_z D=$(maxvirtualdim(t_bpc)) trunc=$(last(res["trunc_err"])) t=$(round(time()-t0; digits=1))s"); flush(stdout)
            (i % (10 * measure_every) == 0 || i == nsteps) && npzwrite(outfile, res)
        end
    end
end

chi, ϵ, hz, beta_max, dτ, tag = parse(Int, ARGS[1]), parse(Float64, ARGS[2]), parse(Float64, ARGS[3]), parse(Float64, ARGS[4]), parse(Float64, ARGS[5]), ARGS[6]
run(chi, ϵ, hz, beta_max, dτ, tag)
