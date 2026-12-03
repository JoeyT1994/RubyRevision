# Benchmark on one GPU: per-layer cost at D = 128 and 196, and the effect of the Trotter step.
include("ruby_resume_lib.jl")
R = "/mnt/home/jtindall/ceph/Data/RubyLattice"
println("GPU: ", CUDA.name(CUDA.device()), "  memory: ", CUDA.totalmem(CUDA.device()) ÷ 2^30, " GiB"); flush(stdout)

function task(name, f)
    println("\n=== $name ==="); flush(stdout); t0 = time()
    try
        f()
    catch err
        println("FAILED: ", sprint(showerror, err)[1:min(end, 600)])
    end
    println("=== $name finished in $(round(time()-t0; digits=1)) s ==="); flush(stdout)
    GC.gc(); CUDA.reclaim()
end

# 1. timing at D = 128 from beta = 200 (h = 0); first 10 layers include compilation
task("D128 timing", () -> begin
    t, s = load_state("$R/ThermalStatesFullDiagram/h0.0Chi128Beta200.0.jld2")
    prev = npzread("$R/ThermalStateResultsFullDiagram/BPChi128h0.0Beta200.0V2.npz")
    cool!(t, s, 0.0, 128, 200.0, last(prev["log_zs"]); dτ = 0.002, nlayers = 30, measure_every = 10)
    println("peak GPU memory used: ", (CUDA.totalmem(CUDA.device()) - CUDA.available_memory()) ÷ 2^20, " MiB")
end)

# 2. Trotter step at D = 64 (h = 0 and h = 2.25): same beta interval with dτ = 0.002 and 0.01
for hz in (0.0, 2.25)
    task("D64 Trotter test h=$hz", () -> begin
        out = Dict{Float64,Any}()
        for dτ in (0.002, 0.01)
            t, s = load_state("$R/ThermalStatesFullDiagram/h$(hz)Chi64Beta200.0.jld2")
            prev = npzread("$R/ThermalStateResultsFullDiagram/BPChi64h$(hz)Beta200.0V2.npz")
            nl = round(Int, 4.0 / (2*dτ))
            res, _, _, tg, tm = cool!(t, s, hz, 64, 200.0, last(prev["log_zs"]); dτ, nlayers = nl, measure_every = nl, verbose = false)
            out[dτ] = (last(res["bp_es"]), last(res["log_zs"]), tg / nl)
            println("  dτ=$dτ: e(β=204)=$(out[dτ][1])  logZ=$(out[dτ][2])  gate time/layer=$(round(out[dτ][3]; digits=3)) s"); flush(stdout)
        end
        println("  |Δe| between steps = $(abs(out[0.002][1] - out[0.01][1]))")
    end)
end

# 3. timing at D = 196 from beta = 100 (h = 0)
task("D196 timing", () -> begin
    t, s = load_state("$R/ThermalStatesFullDiagram/h0.0Chi196Beta100.0.jld2")
    prev = npzread("$R/ThermalStateResultsFullDiagram/BPChi196h0.0Beta100.0CorrLength.npz")
    cool!(t, s, 0.0, 196, 100.0, last(prev["log_zs"]); dτ = 0.002, nlayers = 20, measure_every = 10)
    println("peak GPU memory used: ", (CUDA.totalmem(CUDA.device()) - CUDA.available_memory()) ÷ 2^20, " MiB")
end)
println("\nBENCHMARK COMPLETE")
