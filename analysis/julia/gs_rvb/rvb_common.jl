# Translation-invariant (two-triangle cell) iPEPS for the ruby Heisenberg model, J_t = J_h = J_d = 1, h = 0:
# the simplex-pair RVB state, and a two-site simple update. Conventions of ../gs_ctmrg/ruby_cell.jl: on the brick
# wall every triangle couples spins {1,3} to its east neighbour, {1,2} to its west one, {2,3} vertically. A = the
# positions with x + y even (bond up), B the others. Link classes c = 1 (A east / B west: A{1,3}–B{1,2}),
# 2 (A west / B east: A{1,2}–B{1,3}), 3 (vertical: A{2,3}–B{2,3}). Tensors are arrays T[p, l1, l2, l3], p = s1 + 2 s2
# + 4 s3 (s1 fastest, ITensor's column-major order), l_c the leg on link class c.
include(joinpath(@__DIR__, "..", "gs_ctmrg", "ruby_cell.jl"))
using LinearAlgebra, Printf, Serialization

const PAIR = ([[1, 3], [1, 2], [2, 3]], [[1, 2], [1, 3], [2, 3]])   # PAIR[A or B][c]

# ---------------------------------------------------------------- spin operators (dense)
const SX = ComplexF64[0 1; 1 0] / 2
const SY = ComplexF64[0 -im; im 0] / 2
const SZ = ComplexF64[1 0; 0 -1] / 2
const I2 = Matrix{ComplexF64}(I, 2, 2)
# operator `o` on site k of n, site 1 fastest
function site_op(o, k, n)
    fs = [j == k ? o : I2 for j in n:-1:1]
    return reduce(kron, fs)
end
sdots(i, j, n) = real(sum(site_op(S, i, n) * site_op(S, j, n) for S in (SX, SY, SZ)))
const HTRI = sdots(1, 2, 3) + sdots(2, 3, 3) + sdots(1, 3, 3)          # 8 × 8
# link Hamiltonian of class c on (A spins 1:3, B spins 4:6), index pA + 8 pB
hlink(c) = sum(sdots(a, 3 + b, 6) for a in PAIR[1][c], b in PAIR[2][c])
const HLINK = [hlink(c) for c in 1:3]
const I8 = Matrix{Float64}(I, 8, 8)
const HTRI_A, HTRI_B = kron(I8, HTRI), kron(HTRI, I8)

# ---------------------------------------------------------------- rotations
# (R_π φ)[t1, t2, t3] = φ[t_π(1), t_π(2), t_π(3)]: moves the spin at position j to π(j)
function perm_matrix(π)
    R = zeros(8, 8)
    for t in Iterators.product(0:1, 0:1, 0:1)
        s = (t[π[1]], t[π[2]], t[π[3]])
        R[1 + t[1] + 2t[2] + 4t[3], 1 + s[1] + 2s[2] + 4s[3]] = 1
    end
    return R
end
const RA = perm_matrix((2, 3, 1))   # π_A: 1→2→3→1 maps A's pairs of class 1 → 2 → 3
const RB = perm_matrix((3, 1, 2))   # π_B: 1→3→2→1 maps B's pairs of class 1 → 2 → 3
# C3 image of a tensor: spins rotated, the leg of class c moved to class c + 1
rotate_A(T) = rotate(T, RA)
rotate_B(T) = rotate(T, RB)
function rotate(T, R)
    d = size(T, 2)
    M = R * reshape(T, 8, :)
    T2 = reshape(M, 8, d, d, d)
    return permutedims(T2, (1, 4, 2, 3))   # new[p, l1, l2, l3] = old[p, l3, l1, l2]: old leg c → new leg c + 1
end
c3_symmetrize(T, R) = (T + rotate(T, R) + rotate(rotate(T, R), R)) / 3

# ---------------------------------------------------------------- the pair state and the RVB tensors
function pair_state(c = 1)
    H = HTRI_A + HTRI_B + HLINK[c]
    F = eigen(Symmetric(H))
    return F.values, F.vectors
end

# The simplex RVB: A[p, ...] has exactly one leg k ∈ 1:r (index k + 1) and the others 0 (index 1).
function rvb_tensors(; tol = 1e-12)
    E, V = pair_state(1)
    ψ = reshape(V[:, 1], 8, 8)                       # [pA, pB]
    F = svd(ψ)
    r = count(>(tol), F.S)
    U, S, W = F.U[:, 1:r], F.S[1:r], F.V[:, 1:r]
    d = 1 + r
    A, B = zeros(8, d, d, d), zeros(8, d, d, d)
    UA, WB = U .* sqrt.(S)', W .* sqrt.(S)'
    for c in 1:3
        for k in 1:r
            ix = [1, 1, 1]; ix[c] = k + 1
            A[:, ix...] = UA[:, k]
            B[:, ix...] = WB[:, k]
        end
        UA, WB = RA * UA, RB * WB
    end
    return A, B, (; E, S, r)
end

# ---------------------------------------------------------------- two-site simple update (Vidal form)
mutable struct SUState
    ΓA::Array{Float64, 4}
    ΓB::Array{Float64, 4}
    λ::Vector{Vector{Float64}}
end
# physical tensors: Γ with sqrt(λ) on every leg
function absorb(Γ, λ, pw = 0.5)
    T = copy(Γ)
    for c in 1:3
        sh = ones(Int, 4); sh[c + 1] = length(λ[c])
        T .*= reshape(λ[c] .^ pw, sh...)
    end
    return T
end
physical(st::SUState) = (absorb(st.ΓA, st.λ), absorb(st.ΓB, st.λ))
# leg order (others..., p, c) for the update of link c
const PERMS = [(3, 4, 1, 2), (2, 4, 1, 3), (2, 3, 1, 4)]

function scale_legs(Γ, λ, c, pw)
    T = copy(Γ)
    for c2 in 1:3
        c2 == c && continue
        sh = ones(Int, 4); sh[c2 + 1] = length(λ[c2])
        T .*= reshape(λ[c2] .^ pw, sh...)
    end
    return T
end

# The reduced factors of link c: Q (isometry on the other legs) and R[r, p, k]
function reduced(Γ, λ, c)
    M = permutedims(scale_legs(Γ, λ, c, 1), PERMS[c])
    do1, do2, _, dc = size(M)
    F = qr(reshape(M, do1 * do2, 8 * dc))
    Q = Matrix(F.Q)
    R = Matrix(F.R)
    return Q, reshape(R, size(R, 1), 8, dc), (do1, do2)
end

# Θ[r, p, q, r'] = Σ_k RA[r, p, k] λ_k RB[r', q, k]
function theta(RA_, RB_, λc)
    ra, rb = size(RA_, 1), size(RB_, 1)
    X = reshape(RA_, ra * 8, :) * Diagonal(λc) * transpose(reshape(RB_, rb * 8, :))   # (r p) × (r' q)
    return permutedims(reshape(X, ra, 8, rb, 8), (1, 2, 4, 3))                         # r, p, q, r'
end

function su_step!(st::SUState, c, G, D; cutoff = 1e-14)
    QA, RA_, dA = reduced(st.ΓA, st.λ, c)
    QB, RB_, dB = reduced(st.ΓB, st.λ, c)
    Θ = theta(RA_, RB_, st.λ[c])
    ra, rb = size(Θ, 1), size(Θ, 4)
    # gate on (p, q), index p + 8 q
    X = reshape(permutedims(Θ, (2, 3, 1, 4)), 64, ra * rb)
    X = G * X
    Θ2 = permutedims(reshape(X, 8, 8, ra, rb), (3, 1, 2, 4))                   # r, p, q, r'
    F = svd(reshape(Θ2, ra * 8, 8 * rb))
    keep = max(1, min(D, count(>(cutoff * F.S[1]), F.S)))
    s = F.S[1:keep]; s ./= norm(s)
    U = reshape(F.U[:, 1:keep], ra, 8 * keep)
    Vt = reshape(F.Vt[1:keep, :], keep, 8, rb)                                  # k, q, r'
    newA = reshape(QA * U, dA[1], dA[2], 8, keep)
    newB = reshape(QB * reshape(permutedims(Vt, (3, 2, 1)), rb, 8 * keep), dB[1], dB[2], 8, keep)
    st.λ[c] = s
    st.ΓA = scale_legs(permutedims(newA, invperm(PERMS[c])), st.λ, c, -1)
    st.ΓB = scale_legs(permutedims(newB, invperm(PERMS[c])), st.λ, c, -1)
    st.ΓA ./= norm(st.ΓA); st.ΓB ./= norm(st.ΓB)
    return st
end

# Gate of link c: the link and a third of each triangle term
link_gate(c, τ) = real(exp(-τ * Symmetric(HLINK[c] + (HTRI_A + HTRI_B) / 3)))

# Simple-update ("Vidal", BP at the SU fixed point) energies: per link class, and of the triangles from the link
# clusters (averaged over the three). Returns (E per spin, e_link[1:3], e_tri)
function su_energy(st::SUState)
    el, et = zeros(3), zeros(3)
    for c in 1:3
        _, RA_, _ = reduced(st.ΓA, st.λ, c)
        _, RB_, _ = reduced(st.ΓB, st.λ, c)
        Θ = theta(RA_, RB_, st.λ[c])
        X = reshape(permutedims(Θ, (2, 3, 1, 4)), 64, :)
        ρ = X * X'
        ρ ./= tr(ρ)
        el[c] = tr(ρ * HLINK[c])
        et[c] = tr(ρ * (HTRI_A + HTRI_B)) / 2
    end
    return (2 * mean(et) + sum(el)) / 6, el, mean(et)
end

function run_su!(st, D, τs; nmax = 4000, check = 20, tol = 1e-10, io = stdout, order = 2)
    E_old = Inf
    for τ in τs
        G1 = [link_gate(c, τ) for c in 1:3]
        G2 = [link_gate(c, τ / 2) for c in 1:3]
        E_old = Inf
        for n in 1:nmax
            # second-order Trotter, starting link rotated every step to avoid a C3 bias
            o = circshift([1, 2, 3], n)
            if order == 2
                su_step!(st, o[1], G2[o[1]], D); su_step!(st, o[2], G2[o[2]], D)
                su_step!(st, o[3], G1[o[3]], D)
                su_step!(st, o[2], G2[o[2]], D); su_step!(st, o[1], G2[o[1]], D)
            else
                for c in o
                    su_step!(st, c, G1[c], D)
                end
            end
            if n % check == 0
                E, el, et = su_energy(st)
                @printf(io, "τ = %.4f step %5d  E_SU = %.10f  e_link = %.7f %.7f %.7f  e_tri = %.7f  D = %s\n", τ, n, E, el..., et, join(length.(st.λ), ","))
                flush(io)
                abs(E - E_old) < tol * check * τ / 0.01 && break
                E_old = E
            end
        end
    end
    return st
end

# A random state, C3-symmetrized on both sublattices
function random_state(D; seed = 1)
    rng = Random.Xoshiro(seed)
    A = c3_symmetrize(randn(rng, 8, D, D, D), RA)
    B = c3_symmetrize(randn(rng, 8, D, D, D), RB)
    return SUState(A / norm(A), B / norm(B), [ones(D) for _ in 1:3])
end
# The RVB tensors as an SU starting point (λ = 1)
function rvb_state()
    A, B, _ = rvb_tensors()
    d = size(A, 2)
    return SUState(A, B, [ones(d) for _ in 1:3])
end

# ---------------------------------------------------------------- embedding in a 4 × 2 brick cell (eight triangles)
const LABELS = reshape(collect(1:8), 4, 2)
const SUBLAT = Dict(LABELS[x, y] => (iseven(x + y) ? 1 : 2) for x in 1:4, y in 1:2)
const G8, PAIRS8 = cell_graph_and_spins(LABELS)
brick_cell8() = [(v, 1) for v in LABELS]
# link class of an edge, from the A side's spin pair
function link_class(u, w)
    pu, pw = PAIRS8[(u, w)]
    a, pa = SUBLAT[u[1]] == 1 ? (u, pu) : (w, pw)
    c = findfirst(==(sort(pa)), PAIR[1])
    @assert sort(SUBLAT[u[1]] == 1 ? pw : pu) == PAIR[2][c]
    return c
end

function embed(A, B)
    g = G8
    s = ruby_siteinds(g)
    l = Dict{Any, Index}()
    for e in edges(g)
        c = link_class(src(e), dst(e))
        l[(src(e), dst(e))] = l[(dst(e), src(e))] = Index(size(A, c + 1), "Link,c$c")
    end
    ts = Dictionary{eltype(vertices(g)), ITensor}()
    for v in vertices(g)
        T = SUBLAT[v[1]] == 1 ? A : B
        legs = Vector{Index}(undef, 3)
        for u in neighbors(g, v)
            legs[link_class(v, u)] = l[(v, u)]
        end
        set!(ts, v, ITensor(reshape(T, 2, 2, 2, size(T)[2:4]...), s[v]..., legs...))
    end
    return TensorNetworkState(TensorNetwork(ts, g)), s
end

# Hamiltonian terms in ITensor form on the 8-cell
function bond_ham8(s, u, w)
    pu, pw = PAIRS8[(u, w)]
    su, sw = s[u][pu], s[w][pw]
    return sum(op("sisj", su[i], sw[j]) * op("I", su[3 - i]) * op("I", sw[3 - j]) for i in 1:2, j in 1:2)
end

# BP energy per spin, link-class energies, triangle energies (A, B)
function bp_energies(ψ, s)
    bpc = bp_cache(ψ)
    g = G8
    et = Dict(1 => Float64[], 2 => Float64[])
    el = Dict(c => Float64[] for c in 1:3)
    for v in vertices(g)
        push!(et[SUBLAT[v[1]]], expect_rdm(reduced_density_matrix(bpc, [v]), triangle_ham(s[v], 0.0)))
    end
    for e in edges(g)
        u, w = src(e), dst(e)
        push!(el[link_class(u, w)], expect_rdm(reduced_density_matrix(bpc, [u, w]), bond_ham8(s, u, w)))
    end
    return summarize(et, el)
end
function summarize(et, el)
    eA, eB = mean(et[1]), mean(et[2])
    ec = [mean(el[c]) for c in 1:3]
    E = (eA + eB + sum(ec)) / 6
    spread = maximum(maximum(x) - minimum(x) for x in [collect(values(et)); collect(values(el))])
    return (; E, eA, eB, ec, spread)
end

function ctm_energies(c)
    cell = c.cell
    Lx, Ly = size(cell)
    et = Dict(1 => Float64[], 2 => Float64[])
    el = Dict(k => Float64[] for k in 1:3)
    for x in 1:Lx, y in 1:Ly
        v = cell[x, y]
        push!(et[SUBLAT[v[1]]], expect_rdm(site_rdm(c, (x, y)), triangle_ham(SITES[][v], 0.0)))
        for d in (EAST, NORTH)
            isempty(c.legs[(x, y, d)]) && continue
            w = cell[TensorNetworkQuantumSimulator.shift(c, (x, y), d)...]
            push!(el[link_class(v, w)], expect_rdm(bond_rdm(c, (x, y), d), bond_ham8(SITES[], v, w)))
        end
    end
    return summarize(et, el)
end
const SITES = Ref{Any}(nothing)

function ctm_run(ψ, s, χ; projector = :half, tolerance = 1e-9, maxiter = 40, verbose = true, c0 = nothing)
    SITES[] = s
    c = ICTMRGCache(ψ, brick_cell8(), χ; bond = brickwall)
    c = update(c; projector, observable = c -> ctm_energies(c).E, tolerance, maxiter, verbose)
    return c, ctm_energies(c)
end

# ---------------------------------------------------------------- C3-symmetric simple update
# The physical tensors A, B are kept exactly C3-symmetric in a common gauge (the same virtual basis on the three
# legs, rotate(A) = A). One step: (1) BP gauge fixing, done identically on the three legs, gives the Vidal form
# (Γ_A, Γ_B, λ) with one λ for all links; (2) a simple-update step of link 1; (3) the new leg-1 basis is aligned with
# the old one (orthogonal Procrustes, the same W on both sides of the link, which leaves the state unchanged);
# (4) A, B ← C3 projections. Per step each link class evolves by ≈ τ/3; the fixed points are the stationary points
# of the simple update within the C3-symmetric manifold.

# BP message of a tensor T on leg 1 from messages m on legs 2 and 3: M[k, k'] = Σ T[p,k,a,b] T[p,k',a',b'] m[a,a'] m[b,b']
function bp_message(T, m)
    d = size(T, 2)
    Tm = reshape(permutedims(T, (1, 3, 4, 2)), 8 * d * d, d)                                      # [(p,a,b), k]
    Tmm = reshape(permutedims(reshape(reshape(T, 8 * d, d * d) * kron(m, m), 8, d, d, d), (1, 3, 4, 2)), 8 * d * d, d)
    M = transpose(Tm) * Tmm
    M = (M + M') / 2
    return M / tr(M)
end
function bp_messages(A, B; mA = nothing, mB = nothing, tol = 1e-12, maxiter = 300)
    d = size(A, 2)
    mA = isnothing(mA) ? Matrix{Float64}(I, d, d) / d : mA
    mB = isnothing(mB) ? Matrix{Float64}(I, d, d) / d : mB
    for n in 1:maxiter
        nA = bp_message(A, mB); nB = bp_message(B, nA)
        δ = norm(nA - mA) + norm(nB - mB)
        mA, mB = nA, nB
        δ < tol && break
    end
    return mA, mB
end
function psd_sqrt(m; rtol = 1e-13)
    F = eigen(Symmetric(m))
    s = max.(F.values, rtol * maximum(F.values))
    return F.vectors * Diagonal(sqrt.(s)), F.vectors * Diagonal(1 ./ sqrt.(s))   # X (m = X Xᵀ), X^{-T}
end
apply_legs(T, M) = (d = size(T, 2); d2 = size(M, 2);
    T1 = reshape(reshape(T, 8, d * d * d), 8, d, d, d);
    T1 = reshape(reshape(permutedims(T1, (1, 3, 4, 2)), :, d) * M, 8, d, d, d2);     # leg 1 → last
    T1 = reshape(reshape(permutedims(T1, (1, 3, 4, 2)), :, d) * M, 8, d, d2, d2);    # leg 2
    T1 = reshape(reshape(permutedims(T1, (1, 3, 4, 2)), :, d) * M, 8, d2, d2, d2);   # leg 3
    T1)   # each leg in turn moved to the end and multiplied; three cyclic moves restore the order
# Vidal form of symmetric A, B, from converged BP messages: the same gauge on all three legs
function symmetric_vidal(A, B; msgs = (nothing, nothing))
    mA, mB = bp_messages(A, B; mA = msgs[1], mB = msgs[2])
    X, Xit = psd_sqrt(mA); Y, Yit = psd_sqrt(mB)
    F = svd(transpose(X) * Y)
    λ = F.S / norm(F.S)
    ΓA = apply_legs(A, Xit * F.U); ΓB = apply_legs(B, Yit * F.V)
    # the Vidal form of the network Σ A·B = Σ Γ_A λ Γ_B up to normalisation
    return SUState(ΓA / norm(ΓA), ΓB / norm(ΓB), [copy(λ) for _ in 1:3]), (mA, mB)
end

function sym_su_step(A, B, G, D; msgs = (nothing, nothing))
    st, msgs = symmetric_vidal(A, B; msgs)
    A0, B0 = physical(st)
    su_step!(st, 1, G, D)
    k = length(st.λ[1])
    if k < D     # pad a rank-deficient update
        pad(Γ) = cat(Γ, zeros(8, D - k, D, D); dims = 2)
        st.ΓA, st.ΓB = pad(st.ΓA), pad(st.ΓB); st.λ[1] = [st.λ[1]; fill(1e-12, D - k)]
    end
    A1, B1 = physical(st)
    M = reshape(permutedims(A1, (2, 1, 3, 4)), D, :) * transpose(reshape(permutedims(A0, (2, 1, 3, 4)), D, :)) +
        reshape(permutedims(B1, (2, 1, 3, 4)), D, :) * transpose(reshape(permutedims(B0, (2, 1, 3, 4)), D, :))
    F = svd(M); W = F.U * F.Vt
    leg1(T) = permutedims(reshape(W' * reshape(permutedims(T, (2, 1, 3, 4)), D, :), D, 8, D, D), (2, 1, 3, 4))
    An, Bn = c3_symmetrize(leg1(A1), RA), c3_symmetrize(leg1(B1), RB)
    return An / norm(An), Bn / norm(Bn), msgs, st
end

# C3-symmetric start: the RVB (or a random symmetric tensor) padded to D with small symmetric noise
function sym_start(D, init; noise = 1e-3, seed = 1)
    rng = Random.Xoshiro(seed)
    if init == "rvb"
        A0, B0, _ = rvb_tensors(); d = size(A0, 2)
        A = noise * randn(rng, 8, D, D, D); B = noise * randn(rng, 8, D, D, D)
        A[:, 1:d, 1:d, 1:d] .+= A0; B[:, 1:d, 1:d, 1:d] .+= B0
    else
        A = randn(rng, 8, D, D, D); B = randn(rng, 8, D, D, D)
    end
    A, B = c3_symmetrize(A, RA), c3_symmetrize(B, RB)
    return A / norm(A), B / norm(B)
end

function run_sym_su(A, B, D, τs; nmax = 20000, check = 50, tol = 1e-10, io = stdout, save = nothing)
    msgs = (nothing, nothing)
    st = nothing
    for τ in τs
        G = link_gate(1, τ)
        E_old = Inf
        for n in 1:nmax
            A, B, msgs, st = sym_su_step(A, B, G, D; msgs)
            if n % check == 0
                st2, _ = symmetric_vidal(A, B; msgs)
                E, el, et = su_energy(st2)
                @printf(io, "sym τ = %.4f step %5d  E_SU = %.10f  e_link = %.7f %.7f %.7f  e_tri = %.7f  λ = %s\n", τ, n, E, el..., et,
                    join(round.(st2.λ[1][1:min(6, D)]; digits = 4), ","))
                flush(io)
                abs(E - E_old) < tol * check * τ / 0.01 && break
                E_old = E
            end
        end
        isnothing(save) || save(A, B, τ)
    end
    return A, B
end
