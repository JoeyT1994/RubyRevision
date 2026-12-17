# iCTMRG (TNQS-main ICTMRGCache, brick-wall drawing of the six-triangle cell) energies of a saved state, for a list
# of environment dimensions χ, with BP for comparison.
# usage: julia gs_ctm.jl <state.jls> <h> <χ1,χ2,...> [projector = full] [tiling nx x ny of the 6 × 2 brick cell, e.g. 1x2]
include("ruby_cell.jl")
using Serialization, Printf
file, h, χs = ARGS[1], parse(Float64, ARGS[2]), parse.(Int, split(ARGS[3], ","))
projector = length(ARGS) >= 4 ? Symbol(ARGS[4]) : :full
nx, ny = length(ARGS) >= 5 ? parse.(Int, split(ARGS[5], "x")) : (1, 1)
# the CTMRG cell can be a multiple of the state's cell, so that the environment may break its translations
cell = repeat(ruby_cell(), nx, ny)
ψ, s = deserialize(file)
# the ground states are real (real Hamiltonian, real initial states): drop the zero imaginary parts
imag_max = maximum(v -> maximum(abs, imag.(ITensors.array(ψ[v]))), vertices(ψ))
imag_max < 1e-12 && (ψ = TensorNetworkQuantumSimulator.map_tensors(t -> real(t), ψ))
println("max |imag| = $imag_max")
g = ruby_cell_graph()
b = bp_cache(ψ)
Ebp, m = bp_energy(b, g, s, h), bp_magnetization(b, g, s)
D = TensorNetworkQuantumSimulator.maxvirtualdim(ψ)
@printf("%s: D = %d  E_BP = %.10f  m_BP = %.6f\n", basename(file), D, Ebp, m); flush(stdout)
c = nothing
for χ in χs
    t = @elapsed global c = update(ICTMRGCache(ψ, cell, χ; bond = brickwall); projector, observable = c -> ctm_energy(c, g, s, h)[1], tolerance = 1e-9, maxiter = 40, verbose = true)
    E, spread, terms = ctm_energy(c, g, s, h)
    @printf("RESULT %s h = %.3f D = %d χ = %d cell %dx%d E_BP = %.10f E_iCTMRG = %.10f spread = %.1e (%.1f s)\n", basename(file), h, D, χ, nx, ny, Ebp, E, spread, t)
    flush(stdout)
end
