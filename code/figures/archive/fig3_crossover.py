from style import *; from ruby_data import *; from features import *
import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from scipy.signal import find_peaks, savgol_filter
setup()
hs, b, E, M, CV, S = load_heatmaps()
T = 1 / b[1:]; CV, S, M = CV[1:], S[1:], M[1:]
CHI = np.gradient(M, hs, axis=1, edge_order=2)
gh = np.round(np.arange(0.01, 4.001, 0.01), 2)
gm = np.array([-np.load(f'{ROOT}/GroundStateResults/Chi12hz{h}.npz')['bp_mag'] for h in gh]).real
iT = {t: np.argmin(abs(T - t)) for t in [0.05, 0.02, 0.01, 0.005]}

# plateau edges at T=0.005 from m_z (|m - m_p| < 0.005)
edges = {}
for mp in (0, 1/3, 1/2):
    ok = np.abs(M[iT[0.005]] - mp) < 0.005
    if ok.any(): edges[mp] = (hs[ok][0], hs[ok][-1])
print('plateau ranges at T=0.005:', edges)

fig = plt.figure(figsize=(COL2, 2.75))
gs = fig.add_gridspec(3, 3, width_ratios=[1, 1.45, 1.05], height_ratios=[1, 1, 1], wspace=0.42, hspace=0.12)
axm = fig.add_subplot(gs[:, 0]); axh = fig.add_subplot(gs[:, 1])
axc = [fig.add_subplot(gs[k, 2]) for k in range(3)]

# (a) magnetization curves
grays = {0.05: '#c9c7c2', 0.02: '#9a9893', 0.01: '#5e5c58', 0.005: INK}
for t, c in grays.items():
    axm.plot(hs, M[iT[t]], color=c, lw=1.1, label=r'$%g$' % t)
axm.plot(gh, gm, color=RED, ls=(0, (1.2, 1.2)), lw=1.1, label=r'$0$ (pure)')
for mp, (h1, h2) in edges.items():
    axm.axvspan(h1, h2, color=LIQ, lw=0, zorder=0)
for mp, lab, x in [(0, r'$0$', 0.12), (1/3, r'$\tfrac13$', 1.55), (1/2, r'$\tfrac12$', 2.6), (2/3, r'$\tfrac23$', 3.62)]:
    axm.text(x, mp + 0.03 if mp else 0.03, lab, fontsize=7, color=INK2)
axm.set(xlim=(0, 4), ylim=(0, 1), xlabel=r'$h/J$', ylabel=r'$m_z$')
axm.set_xticks([0, 1, 2, 3, 4]); axm.set_yticks([0, 1/3, 1/2, 2/3, 1]); axm.set_yticklabels(['0', '1/3', '1/2', '2/3', '1'])
axm.legend(loc='lower right', title=r'$T/J$', title_fontsize=6, fontsize=5.8, handlelength=1.2, borderaxespad=0.3, labelspacing=0.2)
panel_label(axm, 'a', x=-0.12)

# (b) susceptibility map with overlays
cmap = sns.color_palette('mako', as_cmap=True)
pc = axh.pcolormesh(hs, T, np.clip(CHI, 0, None), cmap=cmap, norm=PowerNorm(0.5, vmin=0, vmax=0.8), shading='auto', rasterized=True)
axh.set_yscale('log'); axh.set(ylim=(0.005, 1), xlim=(0, 4), xlabel=r'$h/J$', ylabel=r'$T/J$')
axh.contour(hs, T, savgol_filter(np.clip(CHI, 0, None), 9, 2, axis=1), levels=[0.02], colors='white', linewidths=0.8)
# C_v ridges: local maxima in T of C at each h (T < 0.2), prominence-filtered on log-T grid
ridge = []
for j, h in enumerate(hs):
    Tg, cg = logT_resample(T, CV[:, j]); cg = savgol_filter(np.nan_to_num(cg), 41, 3)
    pk, pr = find_peaks(cg, prominence=0.015)
    for p in pk:
        if 0.0055 < Tg[p] < 0.2: ridge.append((h, Tg[p]))
ridge = np.array(ridge)
axh.plot(ridge[:, 0], ridge[:, 1], 'o', ms=2.2, mfc=ORANGE, mec='none', alpha=0.95, label=r'max$_T\,C$')
# chi_m(h) peaks at fixed T: plateau edges
pts = []
for i in range(0, len(T), 1):
    if not (0.0055 < T[i] < 0.08): continue
    x = savgol_filter(CHI[i], 5, 2); pk, _ = find_peaks(x, prominence=0.08)
    pts += [(hs[p], T[i]) for p in pk]
pts = np.array(pts)[::25]
axh.plot(pts[:, 0], pts[:, 1], '^', ms=2.4, mfc=YELLOW, mec='none', label=r'max$_h\,\chi_m$')
axh.plot([], [], color='white', lw=0.8, label=r'$\chi_m = 0.02$')
leg = axh.legend(loc='upper right', fontsize=6, facecolor='#1d2b3a', framealpha=0.85, frameon=True, edgecolor='none', borderpad=0.4)
for t in leg.get_texts(): t.set_color('white')
for mp, x, y in [(r'$m_z{=}0$', 0.04, 0.0075), (r'$\tfrac13$', 1.73, 0.0058), (r'$\tfrac12$', 2.27, 0.0075)]:
    axh.text(x, y, mp, color='white', fontsize=7)
axh.text(1.4, 0.3, r'paramagnet', color='white', fontsize=7, ha='center')
axh.axhline(1e-2, color='white', lw=0.4, ls=':', alpha=0.6); axh.axhline(5e-3, color='white', lw=0.4, ls=':', alpha=0.6)
cb = fig.colorbar(pc, ax=axh, pad=0.015, fraction=0.05, ticks=[0, 0.2, 0.4, 0.8]); cb.ax.set_title(r'$\chi_m$', fontsize=7.5, pad=3); cb.ax.tick_params(labelsize=6.5)
# bond-dimension error bars on the formation / switching temperatures (spread over D = 96, 128, 144)
for hh, Ts in [(0.0, [0.0654, 0.0654, 0.0658]), (2.25, [0.0400, 0.0404, 0.0405]), (2.025, [0.0084, 0.0099, 0.0106])]:
    Tm = np.mean(Ts); axh.errorbar(hh if hh > 0 else 0.03, Tm, yerr=[[Tm - min(Ts)], [max(Ts) - Tm]], fmt='D', ms=3.6, mfc=ORANGE, mec='white', mew=0.6, ecolor='white', elinewidth=0.8, capsize=1.6, zorder=6)

panel_label(axh, 'b', x=-0.1)

# (c) horizontal line cuts at T = 0.005: m, chi_m, C, s all vs h
i5 = iT[0.005]; i10 = iT[0.01]
cuts = [(CHI, r'$\chi_m$', (0, 1.0)), (CV, r'$C$', (0, 0.42)), (S, r'$s$', (0, 0.2))]
for k, (A, lab, yl) in enumerate(cuts):
    ax = axc[k]
    for mp, (h1, h2) in edges.items(): ax.axvspan(h1, h2, color=LIQ, lw=0, zorder=0)
    ax.plot(hs, savgol_filter(A[i10], 5, 2) if k < 2 else A[i10], color=MUTED, lw=0.9, label=r'$T/J=0.01$')
    ax.plot(hs, savgol_filter(A[i5], 5, 2) if k < 2 else A[i5], color=INK, lw=1.0, label=r'$T/J=0.005$')
    ax.set_ylim(*yl); ax.set_xlim(0, 4); ax.set_ylabel(lab, labelpad=1)
    if k < 2: ax.set_xticklabels([])
    ax.locator_params(axis='y', nbins=3)
axc[2].axhline(S0_BETHE, color=BLUE, lw=0.7, ls='--'); axc[2].text(0.5, S0_BETHE - 0.032, r'$\lambda_{\rm Bethe}/3$', color=BLUE, fontsize=6.3)
axc[2].axhline(np.log(2) / 6, color=AQUA, lw=0.7, ls='--'); axc[2].text(2.62, np.log(2) / 6 + 0.008, r'$\ln 2/6$', color=AQUA, fontsize=6.5)
axc[2].set_xlabel(r'$h/J$'); axc[0].legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=5.8, handlelength=1.2, columnspacing=0.8, borderaxespad=0.1)
panel_label(axc[0], 'c', x=-0.22, y=1.12)
fig.savefig(OUT + 'Fig3_crossover.pdf')
fig.savefig('/tmp/claude-2043/-mnt-home-jtindall-Documents-Ruby/d851243a-3588-4a97-9d36-1fc35050bc84/scratchpad/fig3.png', dpi=220)
