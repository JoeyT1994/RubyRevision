# Step 4: two-site (translation-invariant) imaginary-time simple update, from the simplex RVB or a random
# C3-symmetrized state. Saves the SU state after every τ.
# usage: julia rvb_su.jl <D> <init: rvb | rnd | file.jls> [τ list, default 0.05,0.02,0.01,0.005,0.002] [tag]
include("rvb_common.jl")
const OUT = "/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/gs_rvb"
D, init = parse(Int, ARGS[1]), ARGS[2]
τs = length(ARGS) >= 3 ? parse.(Float64, split(ARGS[3], ",")) : [0.05, 0.02, 0.01, 0.005, 0.002]
tag = length(ARGS) >= 4 ? ARGS[4] : init
st = init == "rvb" ? rvb_state() : init == "rnd" ? random_state(D) : deserialize(init)
t0 = time()
for τ in τs
    run_su!(st, D, [τ]; nmax = 6000, check = 30, tol = 1e-10)
    E, el, et = su_energy(st)
    @printf("DONE τ = %.4f D = %d E_SU = %.10f e_link = %.7f %.7f %.7f (%.1f min)\n", τ, D, E, el..., (time() - t0) / 60)
    flush(stdout)
    serialize(joinpath(OUT, "su_$(tag)_D$(D).jls"), st)
end
println("λ spectra:"); for c in 1:3; println("  c = $c: ", round.(st.λ[c]; sigdigits = 4)); end
