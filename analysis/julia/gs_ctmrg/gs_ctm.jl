# iCTMRG (TNQS-main ICTMRGCache, brick-wall drawing of the six-triangle cell) energies of a saved state, for a list
# of environment dimensions χ, with BP for comparison.
# usage: julia gs_ctm.jl <state.jls> <h> <χ1,χ2,...> [projector = full]
include("ruby_cell.jl")
using Serialization, Printf
file, h, χs = ARGS[1], parse(Float64, ARGS[2]), parse.(Int, split(ARGS[3], ","))
projector = length(ARGS) >= 4 ? Symbol(ARGS[4]) : :full
ψ, s = deserialize(file)
g = ruby_cell_graph()
b = bp_cache(ψ)
Ebp, m = bp_energy(b, g, s, h), bp_magnetization(b, g, s)
D = TensorNetworkQuantumSimulator.maxvirtualdim(ψ)
@printf("%s: D = %d  E_BP = %.10f  m_BP = %.6f\n", basename(file), D, Ebp, m); flush(stdout)
c = nothing
for χ in χs
    t = @elapsed global c = update(ICTMRGCache(ψ, ruby_cell(), χ; bond = brickwall); projector, observable = c -> ctm_energy(c, g, s, h)[1], tolerance = 1e-9, maxiter = 40, verbose = true)
    E, spread, terms = ctm_energy(c, g, s, h)
    @printf("RESULT %s h = %.3f D = %d χ = %d E_BP = %.10f E_iCTMRG = %.10f spread = %.1e (%.1f s)\n", basename(file), h, D, χ, Ebp, E, spread, t)
    flush(stdout)
end
