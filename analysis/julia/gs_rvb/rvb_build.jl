# Steps 1–3: the simplex-pair state, the simplex RVB iPEPS, its symmetry checks, BP and iCTMRG energies.
# usage: julia rvb_build.jl [χ list, default 32,81,128]
include("rvb_common.jl")
const OUT = "/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/gs_rvb"
χs = length(ARGS) >= 1 ? parse.(Int, split(ARGS[1], ",")) : [32, 81, 128]

# --- 1. the pair state
E, V = pair_state(1)
println("pair spectrum (lowest 6): ", round.(E[1:6]; digits = 6))
ψ1 = V[:, 1]
Stot2 = sum((sum(site_op(S, k, 6) for k in 1:6))^2 for S in (SX, SY, SZ))
@printf("pair ground state E = %.8f, S(S+1) = %.2e, gap to next = %.6f\n", E[1], real(ψ1' * Stot2 * ψ1), E[2] - E[1])
@printf("  triangle energies %.6f %.6f, link energy %.6f\n", ψ1' * HTRI_A * ψ1, ψ1' * HTRI_B * ψ1, ψ1' * HLINK[1] * ψ1)
@printf("product of simplex pairs (dimer covering): e = E_pair / 6 = %.7f per spin\n", E[1] / 6)
# symmetries of the pair state: swap of the two coupled spins on A (1↔3) and on B (1↔2), and A↔B
swapA = kron(I8, perm_matrix((3, 2, 1))); swapB = kron(perm_matrix((2, 1, 3)), I8)
@printf("  <swap A pair> = %.6f, <swap B pair> = %.6f\n", ψ1' * swapA * ψ1, ψ1' * swapB * ψ1)

# --- C3: (R_A ⊗ R_B) maps the class-c link Hamiltonian to class c + 1
R = kron(RB, RA)
for c in 1:3
    @printf("  |R H_link(%d) R' - H_link(%d)| = %.1e\n", c, mod1(c + 1, 3), norm(R * HLINK[c] * R' - HLINK[mod1(c + 1, 3)]))
end
@assert norm(R * (HTRI_A + HTRI_B) * R' - HTRI_A - HTRI_B) < 1e-12

# --- 2. RVB tensors
A, B, info = rvb_tensors()
println("Schmidt values s_k (ψ = Σ s_k |a_k>|b_k>): ", round.(info.S; digits = 6), "  rank r = $(info.r), D = $(1 + info.r)")
@printf("C3 check of the tensors: |rot(A) - A| = %.1e, |rot(B) - B| = %.1e\n", norm(rotate_A(A) - A), norm(rotate_B(B) - B))
# each component paired on link c equals the class-c pair state
for c in 1:3
    Ac = zeros(8, info.r); Bc = zeros(8, info.r)
    for k in 1:info.r
        ix = [1, 1, 1]; ix[c] = k + 1
        Ac[:, k] = A[:, ix...]; Bc[:, k] = B[:, ix...]
    end
    ψc = vec(Ac * transpose(Bc))
    Ec, Vc = pair_state(c)
    @printf("  class %d: <ψ_c|H_c|ψ_c> = %.8f (pair ground energy %.8f), |<ψ_c|gs_c>| = %.10f\n", c, ψc' * (HTRI_A + HTRI_B + HLINK[c]) * ψc, Ec[1], abs(ψc' * Vc[:, 1]))
end
serialize(joinpath(OUT, "rvb_tensors.jls"), (A, B, info))

# --- 3. energies
ψ, s = embed(A, B)
t = @elapsed bp = bp_energies(ψ, s)
@printf("RVB BP: E = %.10f  e_tri A/B = %.7f %.7f  e_link = %.7f %.7f %.7f  spread = %.1e (%.1f s)\n", bp.E, bp.eA, bp.eB, bp.ec..., bp.spread, t)
flush(stdout)
for χ in χs
    local t = @elapsed c, r = ctm_run(ψ, s, χ)
    @printf("RESULT RVB D = %d χ = %d E_BP = %.10f E_iCTMRG = %.10f e_tri A/B = %.7f %.7f e_link = %.7f %.7f %.7f spread = %.1e (%.1f s)\n",
        1 + info.r, χ, bp.E, r.E, r.eA, r.eB, r.ec..., r.spread, t)
    flush(stdout)
end
