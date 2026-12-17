# Composition of the spin triangles in the thermal state: probability that a triangle is in its S = 3/2 quartet,
# P_{3/2} = (<S_tri^2> - 3/4) / 3, with <S_tri^2> = 9/4 + 2 sum_{i<j} <S_i . S_j>, and the triangle magnetization.
# usage: julia triangle_spin.jl <state.jld2> ...
include("ruby_fast.jl")
for f in ARGS
    t, s = load_state(f)
    t_bpc = BeliefPropagationCache(t); t_bpc = adapt(CuArray{Float32})(t_bpc); dtype = datatype(t_bpc)
    t_bpc = TNQS_.update(t_bpc); rescale!(t_bpc)
    ρ = thermal_rdm(t_bpc, s, [(1,1), (2,1), (3,1)]); trρ = ITensors.tr(ρ)
    out = String[]
    for v in ((1,1), (3,1))
        a = s[v][1:3]
        ss = sum(real(ITensors.tr(ρ * adapt(dtype)(ITensors.op("sisj", a[i], a[j])))[] / trρ) for (i, j) in ((1,2), (2,3), (1,3)))
        sz = sum(real(ITensors.tr(ρ * adapt(dtype)(ITensors.op("Z", a[i])))[] / trρ) for i in 1:3) / 2
        S2 = 9/4 + 2ss
        push!(out, "S^2 = $(round(S2; digits = 4)), P(3/2) = $(round((S2 - 0.75) / 3; digits = 4)), S^z_tri = $(round(-sz; digits = 4))")
    end
    println(basename(f), ":  A: ", out[1], "   B: ", out[2]); flush(stdout)
end
