# Step 4 (symmetric): C3-symmetric two-site simple update (see sym_su_step in rvb_common.jl), from the simplex RVB
# (padded with small symmetric noise) or a random C3-symmetric state. Saves (A, B) after every τ.
# usage: julia rvb_symsu.jl <D> <init: rvb | rnd | file.jls> [τ list] [tag]
# τ is the step of the link-1 gate; per step each link class evolves by ≈ τ/3, so the default
# 0.15,0.06,0.03,0.015,0.006 corresponds to τ_eff = 0.05 … 0.002.
include("rvb_common.jl")
const OUT = "/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/gs_rvb"
D, init = parse(Int, ARGS[1]), ARGS[2]
τs = length(ARGS) >= 3 ? parse.(Float64, split(ARGS[3], ",")) : [0.15, 0.06, 0.03, 0.015, 0.006]
tag = length(ARGS) >= 4 ? ARGS[4] : init
A, B = init in ("rvb", "rnd") ? sym_start(D, init) : deserialize(init)
t0 = time()
save(A, B, τ) = (serialize(joinpath(OUT, "sym_$(tag)_D$(D).jls"), (A, B)); serialize(joinpath(OUT, "sym_$(tag)_D$(D)_tau$(τ).jls"), (A, B));
    @printf("SAVED τ = %.4f (%.1f min)\n", τ, (time() - t0) / 60); flush(stdout))
A, B = run_sym_su(A, B, D, τs; nmax = parse(Int, get(ENV, "NMAX", "6000")), check = 50, tol = 1e-10, save)
st, _ = symmetric_vidal(A, B)
@printf("final D = %d E_SU = %.10f (%.1f min)\n", D, su_energy(st)[1], (time() - t0) / 60)
println("λ: ", round.(st.λ[1]; sigdigits = 4))
