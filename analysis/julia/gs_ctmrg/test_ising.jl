# Validation (a): classical Ising model on the honeycomb lattice with iCTMRG on the six-site brick-wall cell,
# against the exact free energy (Houtappel) and its derivative (energy).
include("ruby_cell.jl")
using TensorNetworkQuantumSimulator: freenergy, contract_site, contract_bond, TensorNetwork
using LinearAlgebra
using Printf
using Statistics: mean

# exact −βf per site: (3/4) ln 2 + 1/(16π²) ∫∫ ln[c³ + 1 − s² (cos a + cos b + cos(a+b))], c = cosh 2K, s = sinh 2K
function exact_lnz(K; n = 600)
    c, s = cosh(2K), sinh(2K)
    acc = 0.0
    for i in 1:n, j in 1:n
        a, b = 2π * (i - 0.5) / n, 2π * (j - 0.5) / n
        acc += log(c^3 + 1 - s^2 * (cos(a) + cos(b) + cos(a + b)))
    end
    return 0.75 * log(2) + acc / n^2 / 4
end

# Ising tensors on the cell graph, T_v = Σ_σ σ^k Π_e √W_e[σ, l_e], with impurity power k
function ising_network(g, K; impurity = Dict())
    l = Dict{Any, Index}()
    for e in edges(g)
        l[e] = Index(2, "e"); l[reverse(e)] = l[e]
    end
    λ1, λ2 = cosh(K), sinh(K)
    α, ϕ = 0.5 * (sqrt(λ1) + sqrt(λ2)), 0.5 * (sqrt(λ1) - sqrt(λ2))
    sqrtW = sqrt(2) * [α ϕ; ϕ α]
    ts = Dictionary{Tuple{Int, Int}, ITensor}()
    for v in vertices(g)
        legs = [l[NamedEdge(v => u)] for u in neighbors(g, v)]
        A = zeros(2, 2, 2)
        k = get(impurity, v, 0)
        for σ in 1:2, a in 1:2, b in 1:2, c in 1:2
            A[a, b, c] += (σ == 1 ? 1 : -1)^k * sqrtW[σ, a] * sqrtW[σ, b] * sqrtW[σ, c]
        end
        set!(ts, v, ITensor(A, legs...))
    end
    return TensorNetwork(ts, g)
end
using Dictionaries: set!
using NamedGraphs: edges, vertices, neighbors

g = ruby_cell_graph()
cell = ruby_cell()
println("β     χ    f_iCTMRG            f_exact             |Δf|       E/bond(iCTMRG)  E/bond(exact)   |ΔE|")
for K in (0.4, 0.6, 0.65, 0.7, 0.9)
    f_ex = -exact_lnz(K)
    δ = 1e-4
    E_ex = -(exact_lnz(K + δ) - exact_lnz(K - δ)) / (2δ) / 1.5     # ⟨σσ⟩ per bond, with sign: E/bond = −⟨σσ⟩
    for χ in (4, 8, 16, 32)
        tn = ising_network(g, K)
        c = update(ICTMRGCache(tn, cell, χ; bond = brickwall); tolerance = 1e-10, maxiter = 300)
        f = real(freenergy(c))
        # ⟨σσ⟩ on every horizontal bond of the cell, by impurities
        corr = Float64[]
        for x in 1:6, y in 1:2
            u, w = cell[x, y], cell[mod1(x + 1, 6), y]
            imp = ising_network(g, K; impurity = Dict(u => 1, w => 1))
            # same legs: rebuild impurity tensors on the cache's indices
            tu = ITensors.replaceinds(imp[u], inds(imp[u]), inds(tn[u])) 
            tw = ITensors.replaceinds(imp[w], inds(imp[w]), inds(tn[w]))
            num = contract_bond(c, (x, y), EAST, [tu], [tw])
            den = contract_bond(c, (x, y), EAST, [tn[u]], [tn[w]])
            push!(corr, real(scalar(num) / scalar(den)))
        end
        @printf("%.2f  %3d  %.12f  %.12f  %.2e   %.10f   %.10f   %.2e  (spread %.1e)\n", K, χ, f, f_ex, abs(f - f_ex), -mean(corr), E_ex, abs(-mean(corr) - E_ex), maximum(corr) - minimum(corr))
    end
end
