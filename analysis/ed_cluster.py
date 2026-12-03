"""Exact diagonalization of the isotropic ruby-lattice Heisenberg model (J_t=J_h=J_d=1) on the
24-spin cluster formed by a 2x2 periodic honeycomb of spin triangles (simplices).
Each inter-simplex link couples the two facing spin pairs all-to-all (2 J_h + 2 J_d bonds).
Counts singlets below the lowest triplet and compares with the number of dimer coverings."""
import numpy as np, itertools, time, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.special import comb

L = 2
cells = [(x, y) for x in range(L) for y in range(L)]
tri = {}
for c in cells:
    tri[('A',) + c] = len(tri)
    tri[('B',) + c] = len(tri)
ntri = len(tri); N = 3 * ntri
# honeycomb links: A(r)-B(r), A(r)-B(r-a1), A(r)-B(r-a2); direction d uses triangle edge d
links = []
for (x, y) in cells:
    a = tri[('A', x, y)]
    for d, (dx, dy) in enumerate([(0, 0), (-1, 0), (0, -1)]):
        b = tri[('B', (x + dx) % L, (y + dy) % L)]
        links.append((a, b, d))
bonds = []
for t in range(ntri):
    s = [3 * t, 3 * t + 1, 3 * t + 2]
    bonds += [(s[0], s[1]), (s[1], s[2]), (s[0], s[2])]
for a, b, d in links:
    ea = [3 * a + d, 3 * a + (d + 1) % 3]
    eb = [3 * b + d, 3 * b + (d + 1) % 3]
    bonds += [(i, j) for i in ea for j in eb]
assert len(set(tuple(sorted(x)) for x in bonds)) == len(bonds), 'duplicate bond'

# dimer coverings of the simplex graph
def n_dimer_coverings():
    adj = {}
    for a, b, d in links:
        adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    cnt = 0
    for choice in itertools.combinations(range(len(links)), ntri // 2):
        used = [v for k in choice for v in links[k][:2]]
        if len(set(used)) == ntri: cnt += 1
    return cnt

def sector_basis(nup):
    states = np.array([sum(1 << i for i in c) for c in itertools.combinations(range(N), nup)], dtype=np.int64)
    states.sort(); return states

def build_H(states):
    D = len(states); idx = lambda s: np.searchsorted(states, s)
    diag = np.zeros(D); rows, cols = [], []
    for (i, j) in bonds:
        bi = (states >> i) & 1; bj = (states >> j) & 1
        diag += np.where(bi == bj, 0.25, -0.25)
        flip = bi != bj
        src = np.nonzero(flip)[0]
        dst = idx(states[src] ^ ((1 << i) | (1 << j)))
        rows.append(dst); cols.append(src)
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    H = sp.csr_matrix((np.full(len(rows), 0.5), (rows, cols)), shape=(D, D))
    return H + sp.diags(diag)

if __name__ == '__main__':
    t0 = time.time()
    nd = n_dimer_coverings()
    print(f'N={N} spins, {ntri} simplices, {len(links)} links, dimer coverings = {nd}', flush=True)
    res = {}
    for nup, k in [(N // 2, 40), (N // 2 + 1, 8)]:
        st = sector_basis(nup); H = build_H(st)
        print(f'Sz={nup - N//2}: dim={len(st)}, nnz={H.nnz}, build {time.time()-t0:.0f}s', flush=True)
        w = np.sort(eigsh(H, k=k, which='SA', tol=1e-10, maxiter=100000)[0])
        res[nup - N // 2] = w
        print(f'  lowest: {np.round(w, 5)}  ({time.time()-t0:.0f}s)', flush=True)
    e0 = res[0][0]; et = res[1][0]
    print(f'E0/N = {e0/N:.6f}; triplet gap = {et - e0:.4f}')
    print('singlet excitation energies below triplet:', np.round(res[0][res[0] < et - 1e-9] - e0, 4))
    np.savez('ed24.npz', sz0=res[0], sz1=res[1], ndimer=nd)
