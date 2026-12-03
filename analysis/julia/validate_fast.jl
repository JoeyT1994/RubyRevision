# Validation at D = 64 (local GPU): beta 200 -> 204 from the saved states, compared with the Float64 first-order reference.
include("ruby_fast.jl")
R = "/mnt/home/jtindall/ceph/Data/RubyLattice"
ref = Dict(0.0 => (-0.4986283606122727, 101.75102965367475), 2.25 => (-0.7150263595128975, 145.97787233935202))   # H100, Float64, first order, dτ = 0.002
for hz in (0.0, 2.25)
    prev = npzread("$R/ThermalStateResultsFullDiagram/BPChi64h$(hz)Beta200.0V2.npz"); lz0 = last(prev["log_zs"])
    println("\n=== h = $hz; reference e(204) = $(ref[hz][1]) ==="); flush(stdout)
    # original first-order scheme in Float32 (with BP fix): reuse cool! with the original gates
    t, s = load_state("$R/ThermalStatesFullDiagram/h$(hz)Chi64Beta200.0.jld2")
    let
        res, _, lz, tg, _ = cool!(t, s, hz, 64, 200.0, lz0; dτ = 0.002, nlayers = 1000, measure_every = 1000, verbose = false, T = Float32, fastbp = true)
        println("first order, Float32, dτ=0.002:  e(204)=$(last(res["bp_es"]))  Δe=$(last(res["bp_es"]) - ref[hz][1])  ΔlogZ=$(lz - ref[hz][2])  time/Δβ=$(round(tg/4; digits=2)) s")
        flush(stdout)
    end
    for dτ in (0.005, 0.01)
        t, s = load_state("$R/ThermalStatesFullDiagram/h$(hz)Chi64Beta200.0.jld2")
        n = round(Int, 4.0 / (4*dτ))
        res, _, lz, tstep = cool_fast!(t, s, hz, 64, 200.0, lz0; dτ, nsteps = n, measure_every = n, verbose = false)
        println("second order, Float32, dτ=$dτ: e(204)=$(last(res["bp_es"]))  Δe=$(last(res["bp_es"]) - ref[hz][1])  ΔlogZ=$(lz - ref[hz][2])  time/Δβ=$(round(tstep*n/4; digits=2)) s")
        flush(stdout)
    end
end
