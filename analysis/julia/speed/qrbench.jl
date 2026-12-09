using CUDA, LinearAlgebra, ITensors
CUDA.allowscalar(false)
D = 196; m, n = 16 * D^2, 4 * D
X = CUDA.randn(Float32, m, n)
tm(f) = (CUDA.synchronize(); t = time(); r = f(); CUDA.synchronize(); (r, time() - t))
for rep in 1:3
    _, t1 = tm(() -> qr(X))                                  # geqrf only (implicit Q)
    _, t2 = tm(() -> (F = qr(X); CuArray(F.Q)))               # thin Q explicitly (orgqr)
    _, t3 = tm(() -> (G = X' * X))                            # Gram GEMM
    _, t4 = tm(() -> (G = Float64.(Array(X' * X)); eigen(Symmetric(G))))
    rep == 3 && println("raw: geqrf $(round(t1;digits=3)) s, geqrf+thin Q $(round(t2;digits=3)) s, Gram GEMM $(round(t3;digits=4)) s, Gram+eigh(cpu f64) $(round(t4;digits=3)) s")
end
# ITensor version with the same index structure as the bond gate: 4 phys untouched (16), 2 bonds D (rows), 2 phys acted + 1 bond (cols)
ph = [Index(2) for _ in 1:6]; b = [Index(D) for _ in 1:3]
A = ITensors.cu(random_itensor(Float32, ph..., b...))
rows = (ph[1], ph[2], ph[3], ph[4], b[1], b[2])
for rep in 1:3
    _, t = tm(() -> qr(A, rows...))
    rep == 3 && println("ITensors qr: $(round(t;digits=3)) s")
end
