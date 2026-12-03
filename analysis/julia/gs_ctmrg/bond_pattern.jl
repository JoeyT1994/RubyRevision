# BP bond energies (the 9 bonds of the cell) and triangle S^z of saved states: is a pattern broken?
include("ruby_cell.jl")
using Serialization, Printf
g = ruby_cell_graph()
for file in ARGS
    ψ, s = deserialize(file)
    b = bp_cache(ψ)
    eb = Dict(e => expect_rdm(reduced_density_matrix(b, [u, w]), H) for (e, H) in bond_terms(g, s) for (u, w) in (e,))
    sz = [expect_rdm(reduced_density_matrix(b, [v]), 0.5 * (op("Z", s[v][1]) * op("I", s[v][2]) * op("I", s[v][3]) + op("I", s[v][1]) * op("Z", s[v][2]) * op("I", s[v][3]) + op("I", s[v][1]) * op("I", s[v][2]) * op("Z", s[v][3]))) for v in sort(collect(vertices(g)))]
    @printf("%s\n  bonds: %s\n  triangle Sz: %s\n", basename(file), join([@sprintf("%d-%d:%.4f", e[1][1], e[2][1], eb[e]) for e in sort(collect(keys(eb)))], " "), join([@sprintf("%.4f", x) for x in sz], " "))
end
