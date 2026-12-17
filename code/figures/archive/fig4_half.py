from style import *; from ruby_data import *; from features import *
import numpy as np, matplotlib.pyplot as plt
from scipy.signal import savgol_filter
setup()
SCR = '/tmp/claude-2043/-mnt-home-jtindall-Documents-Ruby/d851243a-3588-4a97-9d36-1fc35050bc84/scratchpad/'
fig, axs = plt.subplots(2, 2, figsize=(COL2 * 0.62, 3.5), gridspec_kw=dict(hspace=0.45, wspace=0.36))
spec = {64: '200.0', 96: '200.0', 128: '200.0', 144: '100.0'}
cc = chi_colors(spec)
R = {D: load_run(D, '2.25', bm) for D, bm in spec.items()}

# (a) C(T) in the 1/2 plateau + inset: magnetic gap across the plateau (Lambda shape)
ax = axs[0, 0]
for D, r in R.items():
    ax.plot(1 / r['betas'][1:], r['cv'][1:], color=cc[D], lw=1.0, label=r'$%d$' % D)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), ylim=(0, 0.17), xlabel=r'$T/J$', ylabel=r'$C$')
ax.legend(title=r'$D$', loc='upper left', fontsize=5.8, title_fontsize=6.2, handlelength=1.0, ncol=1, labelspacing=0.15, borderaxespad=0.2)
ax.text(0.97, 0.06, r'$h=2.25J$', transform=ax.transAxes, ha='right', fontsize=7)
panel_label(ax, 'a', x=-0.2)
hs, b, E, M, CV, S = load_heatmaps(); CHI = np.gradient(M, hs, axis=1, edge_order=2)
ins = ax.inset_axes([0.58, 0.47, 0.4, 0.45]); inset_style(ins)
def gap(y, lo=40, hi=80):
    m = (b >= lo) & (b <= hi)
    return np.nan if np.any(y[m] <= 0) else -np.polyfit(b[m], np.log(y[m]), 1)[0]
sel = (hs >= 2.2) & (hs <= 2.525)
gh = hs[sel]; gv = np.array([gap(CHI[:, j]) for j in np.nonzero(sel)[0]])
ins.plot(gh, gv, 'o', ms=2.2, color=AQUA, mec='none')
ins.set(xlim=(2.18, 2.54), ylim=(-0.005, 0.11)); ins.set_xticks([2.2, 2.5]); ins.set_yticks([0, 0.1])
ins.set_xlabel(r'$h/J$', fontsize=6, labelpad=0); ins.set_ylabel(r'$\Delta_{\chi}/J$', fontsize=6, labelpad=0)

# (b) entropy: plateau value ~ ln2/6, loop correction negligible
ax = axs[0, 1]
for D, r in R.items():
    T = 1 / r['betas'][1:]
    ax.plot(T, r['s'][1:], color=cc[D], lw=1.0); ax.plot(T, r['s_lc'][1:], color=cc[D], lw=0.9, ls=(0, (2.5, 1.2)))
ax.axhline(np.log(2) / 6, color=AQUA, lw=0.7, ls='--'); ax.text(0.007, np.log(2) / 6 + 0.03, r'$\tfrac{1}{6}\ln 2$', color=AQUA, fontsize=7)
ax.axhline(np.log(2), color=MUTED, lw=0.6, ls=':')
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), ylim=(0, 0.72), xlabel=r'$T/J$', ylabel=r'$s$')
ins = ax.inset_axes([0.55, 0.2, 0.42, 0.36]); inset_style(ins)
for D, r in R.items():
    T = 1 / r['betas'][1:]; m = T < 0.04
    ins.plot(T[m], r['s'][1:][m], color=cc[D], lw=0.9); ins.plot(T[m], r['s_lc'][1:][m], color=cc[D], lw=0.8, ls=(0, (2.5, 1.2)))
ins.axhline(np.log(2) / 6, color=AQUA, lw=0.7, ls='--'); ins.axhline(2 * S0_EXACT, color=MUTED, lw=0.6, ls=':')
ins.text(0.029, 2 * S0_EXACT + 0.001, r'$2\lambda/3$', color=MUTED, fontsize=5.5, ha='right')
ins.set(xlim=(5e-3, 0.03), ylim=(0.1, 0.14)); ins.set_xticks([0.01, 0.02, 0.03]); ins.set_yticks([0.1, 0.12, 0.14])
ins.set_xlabel(r'$T/J$', fontsize=6, labelpad=0)
panel_label(ax, 'b', x=-0.2)

# (c) energy of our T = 0.005J state relative to the T = 0 iPEPS energies of Ref. [7]
ax = axs[1, 0]
i5 = -1
eh = np.interp(REF_HS, hs, E[i5]); de = 100 * (eh - REF_ES) / np.abs(REF_ES)
ok = ~np.isnan(de)
ax.axhline(0, color=INK, lw=0.6)
ax.axvspan(2.2, 2.525, color=LIQ, lw=0, zorder=0); ax.axvspan(2.22, 2.26, color=ORANGE, alpha=0.25, lw=0, zorder=0)
ax.axvspan(1.65, 2.075, color=ORANGE, alpha=0.10, lw=0, zorder=0)
ax.plot(REF_HS[ok], de[ok], 'o-', ms=2.4, lw=0.8, color=BLUE, mec='white', mew=0.3)
for D, hh in [(128, '0.0'), (128, '2.25'), (128, '2.025')]:
    r = load_run(D, hh, '200.0'); e = r['e_lc'][-1]; ref = REF_ES[np.argmin(abs(REF_HS - float(hh)))] if float(hh) != 2.025 else np.interp(2.025, REF_HS[ok], REF_ES[ok])
    ax.plot(float(hh), 100 * (e - ref) / abs(ref), 'D', ms=3.2, color=INK, mec='white', mew=0.4, zorder=5)
ax.set(xlim=(0, 4), ylim=(-0.4, 0.12), xlabel=r'$h/J$', ylabel=r'$\delta e$ (\%)')
ax.text(0.15, 0.075, r'above [7]', fontsize=5.8, color=INK2)
ax.text(0.15, -0.06, r'below [7]', fontsize=5.8, color=INK2)
ax.text(2.56, 0.085, r'$\tfrac12$ (ours)', fontsize=5.8, color=BLUE)
ax.text(1.68, 0.085, r'$\tfrac13$ [7]', fontsize=5.8, color=ORANGE)
ax.plot([], [], 'o-', ms=2.4, lw=0.8, color=BLUE, label=r'$D=96$, BP'); ax.plot([], [], 'D', ms=3.2, color=INK, label=r'$D=128$, loop corr.')
ax.legend(loc='lower left', fontsize=5.6, handlelength=1.2)
panel_label(ax, 'c', x=-0.2)

# (d) switching anomaly at h = 2.025J: converged and finite
ax = axs[1, 1]
spec2 = {64: '200.0', 96: '200.0', 128: '200.0', 144: '100.0'}
cc2 = chi_colors(spec2)
for D, bm in spec2.items():
    r = load_run(D, '2.025', bm); T = 1 / r['betas'][1:]
    ax.plot(T, r['cv'][1:], color=cc2[D], lw=1.0, label=r'$D=%d$' % D)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 0.1), ylim=(0, 1.05), xlabel=r'$T/J$', ylabel=r'$C$')
ax.legend(loc='upper right', fontsize=5.8, handlelength=1.0)
ax.text(0.97, 0.45, r'$h=2.025J$', transform=ax.transAxes, ha='right', fontsize=7)
ins = ax.inset_axes([0.47, 0.13, 0.25, 0.25]); inset_style(ins)
pk = {64: (0.0062, 0.954), 96: (0.0084, 0.533), 128: (0.0099, 0.421)}
ins.plot([1 / D for D in pk], [v[1] for v in pk.values()], 'o-', ms=2.2, lw=0.6, color=INK2)
ins.set(xlim=(0, 0.018), ylim=(0, 1.05)); ins.set_xticks([0, 1/128, 1/64]); ins.set_xticklabels(['0', r'$\tfrac{1}{128}$', r'$\tfrac{1}{64}$'], fontsize=5.4)
ins.set_title(r'$C_{\max}$', fontsize=6, pad=1)
panel_label(ax, 'd', x=-0.2)
fig.savefig(OUT + 'Fig4_half.pdf'); fig.savefig(SCR + 'fig4.png', dpi=220)
print('de near 1/2:', [(h, round(d, 3)) for h, d in zip(REF_HS, de) if 1.9 <= h <= 2.6])
