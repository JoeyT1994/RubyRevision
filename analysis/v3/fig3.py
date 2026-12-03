from gstyle import *
from matplotlib.colors import PowerNorm, ListedColormap
from matplotlib.lines import Line2D
setup()
hs, b, E, M, CV, S = load_heatmaps()
T = 1 / b[1:]; CV, S, M = CV[1:], S[1:], M[1:]
CHI = np.gradient(M, hs, axis=1, edge_order=2)
gh = np.round(np.arange(0.01, 4.001, 0.01), 2)
gm = np.array([-np.load(f'{ROOT}/GroundStateResults/Chi12hz{h}.npz')['bp_mag'] for h in gh]).real
iT = {t: np.argmin(abs(T - t)) for t in [0.05, 0.01, 0.005]}
cmap = ListedColormap(plt.get_cmap('magma')(np.linspace(0.0, 0.95, 256)))

fig = plt.figure(figsize=(FULL, 2.15))
gs = fig.add_gridspec(2, 5, height_ratios=[0.05, 1], width_ratios=[1, 0.16, 1, 1, 1], wspace=0.1, hspace=0.12, left=0.06, right=0.99)
ax = fig.add_subplot(gs[1, 0])
cols = {0.05: VLPURPLE, 0.01: LPURPLE, 0.005: PURPLE}
for t, c in cols.items(): ax.plot(hs, M[iT[t]], color=c, lw=1.2)
ax.plot(gh, gm, color=INK, ls='dashed', lw=0.9)
ax.set(xlim=(0, 4), ylim=(0, 1), xlabel=r'$h/J$'); ax.set_xticks([0, 1, 2, 3, 4])
ax.set_yticks([0, 1/3, 1/2, 2/3, 1]); ax.set_yticklabels([r'$0$', r'$\frac{1}{3}$', r'$\frac{1}{2}$', r'$\frac{2}{3}$', r'$1$'])

hl = [Line2D([], [], color=c, lw=1.2) for c in cols.values()] + [Line2D([], [], color=INK, ls='dashed', lw=0.9)]
ax.legend(hl, [r'$T/J=0.05$', r'$T/J=0.01$', r'$T/J=0.005$', r'$T=0$'], loc='upper left', fontsize=6.3, handlelength=1.6, labelspacing=0.25)

def heat(k, Z, letter, name, norm, ticks, labels):
    ax = fig.add_subplot(gs[1, k]); cax = fig.add_subplot(gs[0, k])
    pc = ax.pcolormesh(hs, T, Z, cmap=cmap, norm=norm, shading='auto', rasterized=True)
    ax.set_yscale('log'); ax.set(xlim=(0, 4), ylim=(0.005, 10), xlabel=r'$h/J$'); ax.set_xticks([0, 1, 2, 3, 4])
    cb = fig.colorbar(pc, cax=cax, orientation='horizontal', ticks=ticks); cax.xaxis.set_ticks_position('top')
    cb.ax.set_xticklabels(labels); cb.ax.tick_params(labelsize=6, length=1.5, pad=1); cb.outline.set_linewidth(0.5)
    cax.text(0, 4.6, r'%s. %s' % (letter, name), transform=cax.transAxes, ha='left', va='bottom')
    if k > 2: ax.set_yticklabels([])
    return ax
ax = heat(2, np.clip(CHI, 0, None), 'B', r'Susceptibility $\chi_m$', PowerNorm(0.6, vmin=0, vmax=1), [0, 0.5, 1], [r'$0$', r'$0.5$', r'$1$'])
ax.set_ylabel(r'Temperature $T/J$', labelpad=1)
heat(3, np.clip(CV, 0, None), 'C', r'Heat capacity $C_v$', PowerNorm(1, vmin=0, vmax=0.5), [0, 0.25, 0.5], [r'$0$', r'$0.25$', r'$0.5$'])
heat(4, S, 'D', r'Entropy density $s$', PowerNorm(0.7, vmin=0, vmax=np.log(2)), [0, np.log(2) / 2, np.log(2)], [r'$0$', r'$0.35$', r'$\ln 2$'])
cax0 = fig.add_subplot(gs[0, 0]); cax0.axis('off'); cax0.text(0, 4.6, r'A. Magnetization $m_z$', transform=cax0.transAxes, ha='left', va='bottom')
save(fig, 'Fig3_v3')
