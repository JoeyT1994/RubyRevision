# BP and iCTMRG energies (per spin, per link class) of a saved two-site SU state, in the 4 × 2 brick cell.
# usage: julia rvb_ctm.jl <su_state.jls | rvb> <χ list> [projector = half] [maxiter = 60]
include("rvb_common.jl")
file, χs = ARGS[1], parse.(Int, split(ARGS[2], ","))
projector = length(ARGS) >= 3 ? Symbol(ARGS[3]) : :half
maxiter = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 60
if file == "rvb"
    A, B, _ = rvb_tensors(); name = "RVB"
else
    x = deserialize(file); name = basename(file)
    if x isa Tuple    # C3-symmetric (A, B) from rvb_symsu.jl
        A, B = x; st, _ = symmetric_vidal(A, B)
        @printf("C3 check: |rot(A) - A| = %.1e |rot(B) - B| = %.1e\n", norm(rotate_A(A) - A), norm(rotate_B(B) - B))
    else
        st = x; A, B = physical(st)
    end
    E, el, et = su_energy(st)
    @printf("%s: E_SU = %.10f e_link = %.7f %.7f %.7f\n", name, E, el...)
end
D = size(A, 2)
ψ, s = embed(A, B)
bp = bp_energies(ψ, s)
@printf("%s D = %d BP: E = %.10f e_tri A/B = %.7f %.7f e_link = %.7f %.7f %.7f spread = %.1e\n", name, D, bp.E, bp.eA, bp.eB, bp.ec..., bp.spread)
flush(stdout)
for χ in χs
    local t = @elapsed c, r = ctm_run(ψ, s, χ; projector, maxiter)
    @printf("RESULT %s D = %d χ = %d %s E_BP = %.10f E_iCTMRG = %.10f e_tri A/B = %.7f %.7f e_link = %.7f %.7f %.7f spread = %.1e (%.1f s)\n",
        name, D, χ, projector, bp.E, r.E, r.eA, r.eB, r.ec..., r.spread, t)
    flush(stdout)
end
