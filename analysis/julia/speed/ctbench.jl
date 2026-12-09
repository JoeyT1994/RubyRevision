USE_CT = get(ENV, "USE_CT", "0") == "1"
USE_CT && @eval using cuTENSOR
using CUDA, ITensors; const NDTensors = ITensors.NDTensors
println("cuTENSOR loaded: ", USE_CT, "  ext: ", Base.get_extension(NDTensors, :NDTensorscuTENSORExt) !== nothing)
D = 196
ph = [Index(2, "p$k") for k in 1:6]; a, b, c = Index(D, "a"), Index(D, "b"), Index(D, "c")
ψ = NDTensors.cu(random_itensor(Float32, ph..., a, b, c))
ma = NDTensors.cu(random_itensor(Float32, a, a')); mb = NDTensors.cu(random_itensor(Float32, b, b'))
ψd = replaceinds(dag(prime(ψ)), prime.(ph), ph)
tm(f) = (CUDA.synchronize(); t = time(); r = f(); CUDA.synchronize(); (r, time() - t))
for rep in 1:3
    M, t = tm(() -> ((ψ * ma) * mb) * ψd)
    rep == 3 && println("BP-style message contraction: $(round(t; digits=3)) s")
end
# bond-gate style: absorb two D x D envs into psi
for rep in 1:3
    _, t = tm(() -> (ψ * ma) * mb)
    rep == 3 && println("absorb two envs: $(round(t; digits=3)) s")
end
