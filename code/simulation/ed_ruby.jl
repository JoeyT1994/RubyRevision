# Matrix-free exact diagonalization of the isotropic ruby-lattice Heisenberg model (J_t = J_h = J_d = 1) on periodic
# clusters of the honeycomb of spin triangles. The cluster is the honeycomb supercell spanned by the columns of M
# (cells = Z^2 / M Z^2); each inter-simplex link couples the two facing spin pairs all-to-all (2 J_h + 2 J_d bonds),
# as in ed_cluster.py. Fixed S^z sectors, Lanczos (KrylovKit) with H v computed on the fly via combinatorial ranking.
# usage: julia -t 16 ed_ruby.jl m11 m12 m21 m22 nlow_sz0 nlow_sz1
using KrylovKit, LinearAlgebra, Printf, NPZ
M = [parse(Int, ARGS[1]) parse(Int, ARGS[2]); parse(Int, ARGS[3]) parse(Int, ARGS[4])]
nlow0, nlow1 = parse(Int, ARGS[5]), parse(Int, ARGS[6])
ncell = abs(det(M)) |> round |> Int
Minv = inv(float(M))
canon(r) = (f = Minv * r; k = floor.(Int, f .+ 1e-9); Tuple(round.(Int, r - M * k)))
cells = unique([canon([x, y]) for x in -10:10 for y in -10:10]); @assert length(cells) == ncell
cid = Dict(c => i for (i, c) in enumerate(cells))
tri(s, c) = 2 * (cid[canon(collect(c))] - 1) + (s == :A ? 0 : 1)          # triangle index, 0-based
ntri = 2ncell; N = 3ntri
bonds = Tuple{Int, Int}[]
for t in 0:ntri-1, (a, b) in ((0, 1), (1, 2), (0, 2)); push!(bonds, (3t + a, 3t + b)); end
links = Tuple{Int, Int, Int}[]
for c in cells, (d, (dx, dy)) in enumerate([(0, 0), (-1, 0), (0, -1)])
    a = tri(:A, c); b = tri(:B, (c[1] + dx, c[2] + dy)); push!(links, (a, b, d - 1))
end
for (a, b, d) in links
    ea = (3a + d, 3a + (d + 1) % 3); eb = (3b + d, 3b + (d + 1) % 3)
    for i in ea, j in eb; push!(bonds, (min(i, j), max(i, j))); end
end
@assert length(unique(bonds)) == length(bonds) "duplicate bond: cluster too small"
println("cluster M = $M: $ncell cells, $ntri simplices, N = $N spins, $(length(bonds)) bonds"); flush(stdout)
const BIN = [binomial(n, k) for n in 0:64, k in 0:64]
@inline function rank(s::UInt64)
    r = 0; k = 1
    while s != 0
        p = trailing_zeros(s); r += BIN[p + 1, k + 1]; k += 1; s &= s - 1
    end
    return r + 1
end
function basis(N, nup)
    D = binomial(N, nup); st = Vector{UInt64}(undef, D); s = UInt64(2)^nup - 1
    for i in 1:D
        st[i] = s; c = s & -s; r = s + c; s = (((r ⊻ s) >> 2) ÷ c) | r     # Gosper's hack
    end
    return st
end
const MASKS = [UInt64(1) << i | UInt64(1) << j for (i, j) in bonds]
function Hmul!(w, v, st)
    Threads.@threads for i in eachindex(st)
        s = st[i]; acc = 0.0; dg = 0.0
        @inbounds for m in MASKS
            b = s & m
            if b == 0 || b == m
                dg += 0.25
            else
                dg -= 0.25; acc += 0.5 * v[rank(s ⊻ m)]
            end
        end
        @inbounds w[i] = dg * v[i] + acc
    end
    return w
end
res = Dict{Int, Vector{Float64}}()
for (dsz, nlow) in ((0, nlow0), (1, nlow1))
    t0 = time(); st = basis(N, N ÷ 2 + dsz)
    println("Sz = $dsz: dim = $(length(st)) ($(round(time() - t0; digits = 1)) s)"); flush(stdout)
    f = v -> Hmul!(similar(v), v, st)
    vals, _, info = eigsolve(f, rand(length(st)) .- 0.5, nlow, :SR; ishermitian = true, krylovdim = max(30, 3nlow), tol = 1e-9, maxiter = 300, verbosity = 0)
    res[dsz] = sort(real(vals))[1:nlow]
    println("  lowest: ", round.(res[dsz]; digits = 5), "  converged $(info.converged)  ($(round(time() - t0; digits = 0)) s)"); flush(stdout)
end
e0 = res[0][1]; et = res[1][1]
@printf("E0/N = %.6f; triplet gap = %.4f\n", e0 / N, et - e0)
println("singlet excitations below the triplet: ", round.(filter(x -> x < et - e0 - 1e-9, res[0] .- e0); digits = 4))
npzwrite("/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/ed/ED_N$(N)_M$(join(vec(M'), "_")).npz", Dict("sz0" => res[0], "sz1" => res[1]))
