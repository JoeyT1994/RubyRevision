"""Six-site pinned test of columnar (Ghosh-Mila) ordering at h=0: chi_O(T), free-dimer collapse, eps=0 seed growth.
Outputs only to ceph/Data/Ruby/Resubmission/six_site."""
from gstyle import *
import os
from matplotlib.lines import Line2D
setup()
D6 = '/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/six_site'
SCRATCH = SCR
EPS = [0.005, 0.01, 0.02]
ECOL = {0.005: VLPURPLE, 0.01: LPURPLE, 0.02: PURPLE}
COV = {'K': [[3, 5, 7], [2, 6, 8], [1, 4, 9]], 'S': [[1, 2, 3], [4, 5, 6], [7, 8, 9]]}

def load(chi, eps):
    d = dict(np.load(f'{D6}/SixSiteChi{chi}h0.0eps{eps}scan.npz')); b = d['betas']; n = len(b)
    bo = d['bond_es'].reshape(n, 9)
    Oc = lambda c: bo[:, np.array(c) - 1].mean(1) - bo[:, np.setdiff1d(np.arange(9), np.array(c) - 1)].mean(1)
    return dict(beta=b, T=1 / b, O=Oc([3, 5, 7]), K=np.array([Oc(c) for c in COV['K']]),
                S=np.array([Oc(c) for c in COV['S']]), e=d['es'], trunc=d['trunc_err'])

R = {(chi, eps): load(chi, eps) for chi in (32, 64) for eps in [0.0] + EPS}
def Opin(chi, eps):  # pinned O with the eps=0 (Trotter-seed) background removed
    r, r0 = R[chi, eps], R[chi, 0.0]
    return r['O'] - np.interp(r['beta'], r0['beta'], r0['O'])

# saturated crystal value of O (no fit parameter): also the pinning energy per pinned dimer, a = |O_sat|
O_SAT = np.mean([Opin(chi, 0.02)[R[chi, 0.02]['T'] < 0.02].mean() for chi in (32, 64)])
A = abs(O_SAT)

# free-dimer references: n_p = occupation of the pinned (Kekule) links at fugacity w = exp(a eps / T)
def bethe_np(w): return np.where(w >= 2, 1.0, w / (w + 8 * np.clip(1 - w / 2, 0, None) ** 2))
cells = [(x, y) for x in range(3) for y in range(3)]; ci = {c: i for i, c in enumerate(cells)}
def exact_np(w, nk=96):
    ks = (np.arange(nk) + 0.5) / nk * 2 * np.pi; tot = 0.0
    for k1 in ks:
        for k2 in ks:
            K = np.zeros((9, 9), complex); Dm = np.zeros((9, 9), complex)
            for (x, y), a in ci.items():
                for t, (bx, by) in enumerate([(x, y), (x - 1, y), (x, y - 1)]):
                    v = (w if t == (2 * x + y) % 3 else 1.0) * np.exp(1j * (k1 * (bx // 3) + k2 * (by // 3)))
                    K[a, ci[(bx % 3, by % 3)]] += v
                    if t == (2 * x + y) % 3: Dm[a, ci[(bx % 3, by % 3)]] += v
            tot += np.trace(np.linalg.solve(K, Dm)).real
    return tot / nk ** 2 / 9
cache = SCRATCH + 'kekule_exact.npz'
if os.path.exists(cache): dd = np.load(cache); LW, NPX = dd['lw'], dd['np']
else:
    LW = np.linspace(0, 1.6, 33); NPX = np.array([exact_np(np.exp(l)) for l in LW]); np.savez(cache, lw=LW, np=NPX)
ordp = lambda n: (3 * n - 1) / 2      # O/O_sat in terms of n_p (unpinned links share the rest equally)

# ---------------- Figure 1: chi_O(T) for each D, plus collapse ----------------
fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.0), gridspec_kw=dict(wspace=0.32))
Tg = np.geomspace(5e-3, 0.04, 200)
for ax, chi, L in zip(axs[:2], (32, 64), 'AB'):
    for eps in EPS:
        r = R[chi, eps]
        ax.plot(r['T'], -Opin(chi, eps) / eps, color=ECOL[eps], lw=1.3)
        ax.plot(Tg, A * ordp(bethe_np(np.exp(A * eps / Tg))) / eps, color=ECOL[eps], lw=0.8, ls=(0, (1, 1.2)))
    ax.plot(Tg, A * A / Tg, color=REF, lw=0.8, ls=(0, (3, 2)))
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(5e-3, 0.5); ax.set_ylim(1, 400)
    ax.axvline(0.0655, color=GRID, lw=2.5, zorder=0); ax.text(0.071, 1.3, r'$T_f$', color=GRAY, fontsize=7)
    ax.set_xlabel(r'Temperature $T/J$'); title(ax, L, r'$-\chi_O=-O/\epsilon$, $D=%d$' % chi)
ax = axs[2]
for chi, ls in ((32, (0, (2, 1))), (64, '-')):
    for eps in EPS:
        r = R[chi, eps]; m = r['T'] < 0.05
        ax.plot(A * eps / r['T'][m], Opin(chi, eps)[m] / O_SAT, color=ECOL[eps], lw=1.2, ls=ls)
x = np.linspace(0, 1.6, 300)
ax.plot(x, ordp(bethe_np(np.exp(x))), color=REF, lw=0.9, ls=(0, (3, 2)))
ax.plot(LW, ordp(NPX), color=GRAY, lw=0.9, ls=(0, (1, 1.2)))
ax.axvline(np.log(2), color=GRID, lw=0.8, zorder=0)
ax.set_xlim(0, 1.6); ax.set_ylim(0, 1.05); ax.set_xlabel(r'$a\epsilon/T$')
title(ax, 'C', r'$O/O_{\rm sat}$ vs $a\epsilon/T$, $T<0.05J$')
hl = [Line2D([], [], color=ECOL[e], lw=1.4) for e in EPS] + [Line2D([], [], color=INK, ls=(0, (2, 1)), lw=1.1),
      Line2D([], [], color=INK, lw=1.1), Line2D([], [], color=REF, ls=(0, (3, 2)), lw=0.9), Line2D([], [], color=GRAY, ls=(0, (1, 1.2)), lw=0.9)]
toplegend(fig, hl, [r'$\epsilon=%g$' % e for e in EPS] + [r'$D=32$', r'$D=64$', 'free dimers (Bethe)', 'free dimers (exact)'], ncol=7, y=0.99)
fig.savefig(D6 + '/six_site_chiO.pdf'); fig.savefig(D6 + '/six_site_chiO.png', dpi=200)

# ---------------- Figure 2: eps=0 seed ----------------
fig, ax = plt.subplots(figsize=(COL, 1.9))
for chi, ls in ((32, (0, (2, 1))), (64, '-')):
    r = R[chi, 0.0]
    ax.plot(r['T'], np.sqrt((r['K'] ** 2).sum(0)) / A, color=PURPLE, lw=1.2, ls=ls)
    ax.plot(r['T'], np.sqrt((r['S'] ** 2).sum(0)) / A, color=GRAY, lw=1.0, ls=ls)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(5e-3, 0.5); ax.set_xlabel(r'Temperature $T/J$')
ax.set_title(r'$\epsilon=0$: residual pattern amplitude $|\psi|/|O_{\rm sat}|$', loc='left')
toplegend(fig, [Line2D([], [], color=PURPLE), Line2D([], [], color=GRAY), Line2D([], [], color=INK, ls=(0, (2, 1)), lw=1.1), Line2D([], [], color=INK, lw=1.1)],
          ['columnar', 'staggered', r'$D=32$', r'$D=64$'], ncol=4, y=0.99)
fig.savefig(D6 + '/six_site_seed.pdf'); fig.savefig(D6 + '/six_site_seed.png', dpi=200)

# ---------------- numbers ----------------
print(f'O_sat = {O_SAT:.4f}  (a = {A:.4f});  Bethe freezing at a eps/T = ln2 -> eps/T = {np.log(2)/A:.3f};  free Curie T*chi_O = {-A*A:.3f}')
print('\n chi   eps   reached-beta  T*chi_O at T=0.1,0.05,0.03,0.02,0.015,0.01,0.005   |  eps/T at O/Osat=0.5, 0.98')
for chi in (32, 64):
    for eps in EPS:
        r = R[chi, eps]; o = Opin(chi, eps)
        tc = ['%+.3f' % (T * o[np.argmin(abs(r['T'] - T))] / eps) if r['T'].min() <= T * 1.001 else '  --  ' for T in (0.1, 0.05, 0.03, 0.02, 0.015, 0.01, 0.005)]
        f = o / O_SAT; xs = []
        for lev in (0.5, 0.98):
            i = np.argmax(f >= lev)
            xs.append('%.3f' % (eps / np.interp(lev, f[i-1:i+1], r['T'][i-1:i+1])) if f.max() >= lev else ' -- ')
        print(f' {chi:3d} {eps:.3f}  {r["beta"][-1]:6.1f}   ' + ' '.join(tc) + '  |  ' + '  '.join(xs))
print('\n eps=0 seed: growth rate theta of columnar amplitude |psi| (fit ln|psi| vs beta for beta >= 40)')
for chi in (32, 64):
    r = R[chi, 0.0]; m = r['beta'] >= 40; psi = np.sqrt((r['K'] ** 2).sum(0))
    p, cov = np.polyfit(r['beta'][m], np.log(psi[m]), 1, cov=True)
    ps = np.sqrt((r['S'] ** 2).sum(0))
    print(f' D={chi}: beta 40->{r["beta"][-1]:.0f}: |psi_K|/a {psi[m][0]/A:.2e} -> {psi[-1]/A:.2e}; theta = {p[0]:+.2e} +- {np.sqrt(cov[0,0]):.1e} J;'
          f' |psi_S|/a {ps[m][0]/A:.2e} -> {ps[-1]/A:.2e};  e(beta_max) = {r["e"][-1]:.7f}, max trunc = {r["trunc"].max():.1e}')

# ---------------- SM figure (half width, as the other SM figures) ----------------
fig, axs = plt.subplots(1, 2, figsize=(COL, 1.75), gridspec_kw=dict(wspace=0.38))
ax = axs[0]
for chi, ls in ((32, (0, (2, 1))), (64, '-')):
    for eps in EPS:
        r = R[chi, eps]; ax.plot(r['T'], -Opin(chi, eps) / eps, color=ECOL[eps], lw=1.1, ls=ls)
Tc = np.geomspace(5e-3, 0.06, 50); ax.plot(Tc, A * A / Tc, color=REF, lw=0.8, ls=(0, (3, 2)))
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(5e-3, 0.5); ax.set_ylim(1, 400)
ax.set_xlabel(r'Temperature $T/J$'); title(ax, 'A', r'$-\chi_O$')
ax = axs[1]
for chi, ls in ((32, (0, (2, 1))), (64, '-')):
    for eps in EPS:
        r = R[chi, eps]; m = r['T'] < 0.05
        ax.plot(A * eps / r['T'][m], Opin(chi, eps)[m] / O_SAT, color=ECOL[eps], lw=1.1, ls=ls)
ax.plot(x, ordp(bethe_np(np.exp(x))), color=REF, lw=0.8, ls=(0, (3, 2)))
ax.set_xlim(0, 1.6); ax.set_ylim(0, 1.05); ax.set_xlabel(r'$a\epsilon/T$'); title(ax, 'B', r'$O/O_{\rm sat}$')
hl = [Line2D([], [], color=ECOL[e], lw=1.3) for e in EPS] + [Line2D([], [], color=INK, ls=(0, (2, 1)), lw=1.0), Line2D([], [], color=INK, lw=1.0), Line2D([], [], color=REF, ls=(0, (3, 2)), lw=0.8)]
toplegend(fig, hl, [r'$\epsilon=%g$' % e for e in EPS] + [r'$D=32$', r'$D=64$', 'free dimers'], ncol=3, y=0.99)
fig.savefig(OUT + 'S_sixsite_pin.pdf'); fig.savefig(D6 + '/S_sixsite_pin.png', dpi=200)
