@eval module $(gensym())
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: ICTMRGCache, brickwall, freenergy, site_rdm, prime
using Graphs: add_edge!
using NamedGraphs: NamedGraph, NamedEdge
using Random
using Test: @testset, @test

# The honeycomb lattice with a six-site cell (the sites around a hexagon, and the chords between
# opposite ones), drawn as a 6 × 2 brick wall.
function hexagon_cell()
    g = NamedGraph(collect(1:6))
    for i in 1:6
        add_edge!(g, NamedEdge(i => mod1(i + 1, 6)))
    end
    for i in 1:3
        add_edge!(g, NamedEdge(i => i + 3))
    end
    return g, [1 4; 2 3; 5 6; 4 1; 3 2; 6 5]
end

# exact −βf per site of the honeycomb Ising model (Houtappel), by quadrature
function honeycomb_lnz(K; n = 400)
    c, s = cosh(2K), sinh(2K)
    acc = sum(log(c^3 + 1 - s^2 * (cos(a) + cos(b) + cos(a + b))) for a in (2π / n) .* ((1:n) .- 0.5), b in (2π / n) .* ((1:n) .- 0.5))
    return 0.75 * log(2) + acc / n^2 / 4
end

@testset "iCTMRG: honeycomb Ising free energy at K = $K" for K in (0.4, 0.9)
    g, cell = hexagon_cell()
    tn = ising_partitionfunction(g, K)
    cache = update(ICTMRGCache(tn, cell, 16; bond = brickwall); tolerance = 1.0e-8, maxiter = 100)
    @test real(freenergy(cache)) ≈ -honeycomb_lnz(K) atol = 1.0e-9
end

@testset "iCTMRG: square lattice Ising, 1 × 1 cell tiled 3 × 3" begin
    # the 3 × 3 torus is the cell graph of the square lattice with a 3 × 3 unit cell
    g = named_grid((3, 3); periodic = true)
    K = 0.3
    tn = ising_partitionfunction(g, K)
    cell = [(x, y) for x in 1:3, y in 1:3]
    cache = update(ICTMRGCache(tn, cell, 16); tolerance = 1.0e-8, maxiter = 100)
    # Onsager: −βf = ln 2 + 1/(8π²) ∫∫ ln[cosh²(2K) − sinh(2K)(cos a + cos b)]
    n = 200
    θ = (2π / n) .* ((1:n) .- 0.5)
    f = -(log(2) + sum(log(cosh(2K)^2 - sinh(2K) * (cos(a) + cos(b))) for a in θ, b in θ) / n^2 / 2)
    @test real(freenergy(cache)) ≈ f atol = 1.0e-8
end

@testset "iCTMRG: a product state is exact" begin
    Random.seed!(1)
    g, cell = hexagon_cell()
    ψ = random_tensornetworkstate(ComplexF64, g, "S=1/2"; bond_dimension = 1)
    cache = update(ICTMRGCache(ψ, cell, 4; bond = brickwall); maxiter = 10)
    for x in 1:6, y in 1:2
        v = cell[x, y]
        @test Array(site_rdm(cache, (x, y)), siteinds(ψ, v)..., prime.(siteinds(ψ, v))...) ≈
            Array(reduced_density_matrix(ψ, [v]; alg = "bp"), siteinds(ψ, v)..., prime.(siteinds(ψ, v))...)
    end
end
end
