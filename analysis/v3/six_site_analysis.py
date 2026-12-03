"""Order-parameter susceptibility of the columnar simplex crystal from the six-site pinned runs."""
from gstyle import *
import glob, os
from matplotlib.lines import Line2D
setup()
D6 = '/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/six_site'
O_CRYSTAL = -1.5      # paired-link energy of an isolated simplex pair; unpaired links ~ 0

def load(chi, eps, tag=None):
    if tag is None:
        for tg in ('scan', 'local'):
            r = load(chi, eps, tg)
            if r is not None: return r
        return None
    f = f'{D6}/SixSiteChi{chi}h0.0eps{eps}{tag}.npz'
    if not os.path.exists(f): return None
    d = dict(np.load(f)); b = d['betas']; n = len(b)
    if n == 0: return None
    bonds = d['bond_es'].reshape(n, 9); pat = d['pattern'].astype(int) - 1
    other = np.setdiff1d(np.arange(9), pat)
    O = bonds[:, pat].mean(1) - bonds[:, other].mean(1)
    return dict(beta=b, T=1 / b, O=O, e=d['es'], logz=d['log_zs'], trunc=d['trunc_err'])

EPS = [0.005, 0.01, 0.02]
ECOL = {0.005: VLPURPLE, 0.01: LPURPLE, 0.02: PURPLE}
fig, axs = plt.subplots(1, 2, figsize=(COL, 1.8), sharey=True, gridspec_kw=dict(wspace=0.12))
table = []
for ax, chi in zip(axs, (32, 64)):
    r0 = load(chi, 0.0)
    for eps in EPS:
        r = load(chi, eps)
        if r is None: continue
        O = r['O'] - (np.interp(r['beta'], r0['beta'], r0['O']) if r0 is not None else 0)
        ax.plot(r['T'], O / eps, color=ECOL[eps], lw=1.2)
        for T in (0.1, 0.05, 0.02, 0.01, 0.005):
            if r['T'].min() <= T * 1.001:
                i = np.argmin(abs(r['T'] - T)); table.append((chi, eps, T, O[i], O[i] / eps, O[i] / O_CRYSTAL))
    ax.set_xscale('log'); ax.set_xlim(5e-3, 2); ax.set_xlabel(r'Temperature $T/J$')
    ax.set_title(r'%s. $D=%d$' % ('AB'[chi == 64], chi), loc='left')
axs[0].set_ylabel(r'$\chi_O = O/\epsilon$')
toplegend(fig, [Line2D([], [], color=ECOL[e], lw=1.4) for e in EPS], [r'$\epsilon=%g$' % e for e in EPS], ncol=3, y=0.98)
fig.savefig(D6+'/S_six_site_susceptibility.pdf'); fig.savefig(D6+'/S_six_site_susceptibility.png', dpi=200)

# Curie-scaled susceptibility and scaling collapse O(eps/T) below T_f
fig, axs = plt.subplots(1, 2, figsize=(COL, 1.8), gridspec_kw=dict(wspace=0.4))
MK = {32: 'o', 64: 's'}
for chi in (32, 64):
    r0 = load(chi, 0.0)
    for eps in EPS:
        r = load(chi, eps)
        if r is None: continue
        O = r['O'] - (np.interp(r['beta'], r0['beta'], r0['O']) if r0 is not None else 0)
        ls = '-' if chi == 64 else (0, (2, 1))
        axs[0].plot(r['T'], r['T'] * O / eps, color=ECOL[eps], lw=1.1, ls=ls)
        m = r['T'] < 0.06
        axs[1].plot(eps / r['T'][m], O[m] / O_CRYSTAL, color=ECOL[eps], lw=1.1, ls=ls)
axs[0].set_xscale('log'); axs[0].set_xlim(5e-3, 2); axs[0].set_xlabel(r'Temperature $T/J$'); title(axs[0], 'A', r'$T\chi_O$')
axs[1].set_xscale('log'); axs[1].set_xlabel(r'$\epsilon J/T$'); title(axs[1], 'B', r'$O/O_{\rm crystal}$, $T<0.06J$')
hl = [Line2D([], [], color=ECOL[e], lw=1.4) for e in EPS] + [Line2D([], [], color=INK, ls=(0, (2, 1)), lw=1.1), Line2D([], [], color=INK, lw=1.1)]
toplegend(fig, hl, [r'$\epsilon=%g$' % e for e in EPS] + [r'$D=32$', r'$D=64$'], ncol=5, y=0.98)
fig.savefig(D6+'/S_six_site_scaling.pdf'); fig.savefig(D6+'/S_six_site_scaling.png', dpi=200)
print(' chi   eps     T       O         O/eps     O/O_crystal')
for row in table: print(' %3d  %.3f  %.3f  %+.5f  %+.4f  %+.5f' % row)
for chi in (32, 64):
    r0 = load(chi, 0.0)
    if r0 is not None:
        print(f'chi={chi} eps=0: reached beta={r0["beta"][-1]:.1f}, max|O|={np.abs(r0["O"]).max():.2e}, e(last)={r0["e"][-1]:.6f}, max trunc/step-block={r0["trunc"].max():.2e}')
