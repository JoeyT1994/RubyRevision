# Probability that a triangle is fully polarized (|up up up>), and that two neighbouring triangles both are, from the
# two-triangle BP reduced density matrix. usage: julia polarized_triangles.jl <state.jld2> ...
include("ruby_fast.jl")
for f in ARGS
    t, s = load_state(f)
    t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{Float32})(t_bpc); dtype = datatype(t_bpc)
    t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
    ρ = thermal_rdm(t_bpc, s, [(1,1), (2,1), (3,1)]); trρ = real(ITensors.tr(ρ))
    # the field polarizes towards the Z = -1 ("Dn") state in our convention (m_z = -<Z>)
    proj(v) = reduce(*, [(0.5 * (ITensors.op("I", s[v][i]) - ITensors.op("Z", s[v][i]))) for i in 1:3])
    ex(o) = (r = ρ * adapt(dtype)(o); real(isempty(inds(r)) ? r[] : ITensors.tr(r)[]) / trρ)
    pA, pB = ex(proj((1,1))), ex(proj((3,1))); pAB = ex(proj((1,1)) * proj((3,1)))
    println(basename(f), ":  P(A polarized) = $(round(pA; digits = 4))  P(B) = $(round(pB; digits = 4))  P(both) = $(round(pAB; digits = 5))  (independent: $(round(pA * pB; digits = 4)))"); flush(stdout)
end
