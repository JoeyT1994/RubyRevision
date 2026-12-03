from jstyle import *
from features import logT_resample
from scipy.signal import find_peaks, savgol_filter
from matplotlib.colors import ListedColormap, PowerNorm
setup()
hs, b, E, M, CV, S = load_heatmaps()
T = 1 / b[1:]; CV, S, M = CV[1:], S[1:], M[1:]
CHI = np.gradient(M, hs, axis=1, edge_order=2)
gh = np.round(np.arange(0.01, 4.001, 0.01), 2)
gm = np.array([-np.load(f'{ROOT}/GroundStateResults/Chi12hz{h}.npz')['bp_mag'] for h in gh]).real
iT = {t: np.argmin(abs(T - t)) for t in [0.05, 0.01, 0.005]}

# crossover markers shared by panels B-D: low-T maxima of C(T) at fixed h (thinned)
ridge = []
for j, h in enumerate(hs):
    if j % 2: continue
    Tg, cg = logT_resample(T, CV[:, j]); cg = savgol_filter(np.nan_to_num(cg), 41, 3)
    pk, _ = find_peaks(cg, prominence=0.015)
    ridge += [(h, Tg[p]) for p in pk if 0.0055 < Tg[p] < 0.2]
ridge = np.array(ridge)
chis_s = savgol_filter(np.clip(CHI, 0, None), 9, 2, axis=1)
dpts = [(0.03, [0.0654, 0.0654, 0.0658]), (2.25, [0.0400, 0.0404, 0.0405]), (2.025, [0.0084, 0.0099, 0.0106])]

fig = plt.figure(figsize=(21, 6.0))
gs = fig.add_gridspec(2, 5, height_ratios=[0.06, 1], width_ratios=[1, 0.1, 1, 1, 1], wspace=0.2, hspace=0.08)
# A. magnetization
ax = fig.add_subplot(gs[1, 0])
cols = {0.05: 'lightgray', 0.01: 'gray', 0.005: 'black'}
for t, c in cols.items():
    ax.plot(hs, M[iT[t]], color=c, label=r'$T/J = %g$' % t)
ax.plot(gh, gm, color='red', ls='dotted', label=r'${\rm GS}$')
ax.set(xlim=(0, 4), ylim=(0, 1)); ax.set_xticks([0, 1, 2, 3, 4]); ax.set_yticks([0, 1/3, 1/2, 2/3, 1])
ax.set_yticklabels([r'$0$', r'$\frac{1}{3}$', r'$\frac{1}{2}$', r'$\frac{2}{3}$', r'$1$'])
ax.set_xlabel(r'$h/J$'); ax.set_ylabel(r'$m_z$')
ax.legend(loc='lower right', fontsize=fs - 6, handlelength=1.4, borderaxespad=0.3)
zoombox(ax, 1.7, 2.6, 0.29, 0.55)
ia = inset(ax, [0.06, 0.6, 0.5, 0.36])
for t, c in cols.items(): ia.plot(hs, M[iT[t]], color=c, lw=2.5)
ia.plot(gh, gm, color='red', ls='dotted', lw=2.5)
ia.yaxis.tick_right(); ia.set(xlim=(1.7, 2.6), ylim=(0.29, 0.55)); ia.set_xticks([1.8, 2.2, 2.6]); ia.set_yticks([1/3, 1/2]); ia.set_yticklabels([r'$\frac{1}{3}$', r'$\frac{1}{2}$'])
ia.set_xlabel(r'$h/J$', fontsize=fs - 5, labelpad=0)
label(ax, 'A', x=-0.2, y=1.03)

def heat(k, Z, title, norm, ticks, ticklabels=None, cmrange=(5, 250)):
    ax = fig.add_subplot(gs[1, k]); cax = fig.add_subplot(gs[0, k])
    cmap = ListedColormap(sns.color_palette('rocket', 256)[cmrange[0]:cmrange[1]])
    pc = ax.pcolormesh(hs, T, Z, cmap=cmap, norm=norm, shading='auto', rasterized=True)
    ax.set_yscale('log'); ax.set(xlim=(0.025, 4), ylim=(0.005, 10)); ax.set_xticks([0.025, 1, 2, 3, 4]); ax.set_xticklabels(['0', '1', '2', '3', '4'])
    ax.set_xlabel(r'$h/J$')
    ax.contour(hs, T, chis_s, levels=[0.02], colors='white', linewidths=2, linestyles='dashed')
    ax.plot(ridge[:, 0], ridge[:, 1], 'o', ms=4.5, mfc='white', mec='none', alpha=0.9)
    for hh, Ts in dpts:
        Tm = np.mean(Ts); ax.errorbar(hh, Tm, yerr=[[Tm - min(Ts)], [max(Ts) - Tm]], fmt='D', ms=8, mfc='#7ec8e3', mec='white', mew=1.2, ecolor='white', capsize=3, zorder=6)
    cb = fig.colorbar(pc, cax=cax, orientation='horizontal', ticks=ticks); cax.xaxis.set_ticks_position('top')
    cb.ax.set_xticklabels(ticklabels if ticklabels else [r'$%g$' % t for t in ticks])
    cb.ax.tick_params(labelsize=fs - 2); cax.set_title(title, fontsize=fs + 1, pad=30)
    cax.text(-0.02, 5.2, r'\textbf{%s.}' % 'BCD'[k - 2], transform=cax.transAxes, ha='left', va='bottom', fontsize=fs + 2)
    return ax
ax = heat(2, np.clip(CHI, 0, None), r'${\rm Susceptibility}\ \chi_m$', PowerNorm(0.6, vmin=0, vmax=1), [0, 0.5, 1])
ax.set_ylabel(r'${\rm Temperature}\ T/J$')
for x, y, s in [(0.06, 0.0072, r'$m_z{=}0$'), (1.55, 0.0058, r'$\frac{1}{3}$'), (2.28, 0.0072, r'$\frac{1}{2}$')]:
    ax.text(x, y, s, color='white', fontsize=fs - 2)
ax = heat(3, np.clip(CV, 0, None), r'${\rm Heat\ Capacity}\ C_v$', PowerNorm(1, vmin=0, vmax=0.5), [0, 0.25, 0.5], cmrange=(10, 250))
ax.set_yticklabels([])
ax = heat(4, S, r'${\rm Entropy\ Density}\ s$', PowerNorm(0.7, vmin=0, vmax=np.log(2)), [0, 0.5 * np.log(2), np.log(2)], [r'$0$', r'$\ln(\sqrt{2})$', r'$\ln(2)$'], cmrange=(10, 150))
ax.set_yticklabels([])
save(fig, 'Fig3_heatmaps_v2')
