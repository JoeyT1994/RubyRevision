from gstyle import *
from plateaus import *
from matplotlib.colors import PowerNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
setup()
hs, beta, T, M, CHI, CV, S = load_grid()
gh = np.round(np.arange(0.01, 4.001, 0.01), 2)
gm = np.array([-np.load(f'{ROOT}/GroundStateResults/Chi12hz{h}.npz')['bp_mag'] for h in gh]).real
iT = {t: np.argmin(abs(T - t)) for t in [0.05, 0.01, 0.005]}
cmap = ListedColormap(plt.get_cmap('magma')(np.linspace(0.0, 0.95, 256)))

fig = plt.figure(figsize=(FULL, 2.15))
gs = fig.add_gridspec(2, 5, height_ratios=[0.05, 1], width_ratios=[1, 0.16, 1, 1, 1.05], wspace=0.1, hspace=0.12, left=0.06, right=0.95)
# A. magnetization
ax = fig.add_subplot(gs[1, 0])
cols = {0.05: VLPURPLE, 0.01: LPURPLE, 0.005: PURPLE}
for t, c in cols.items(): ax.plot(hs, M[iT[t]], color=c, lw=1.2)
ax.plot(gh, gm, color=INK, ls='dashed', lw=0.9)
ax.set(xlim=(0, 4), ylim=(0, 1), xlabel=r'$h/J$'); ax.set_xticks([0, 1, 2, 3, 4])
ax.set_yticks([0, 1/3, 1/2, 2/3, 1]); ax.set_yticklabels([r'$0$', r'$\frac{1}{3}$', r'$\frac{1}{2}$', r'$\frac{2}{3}$', r'$1$'])
hl = [Line2D([], [], color=c, lw=1.2) for c in cols.values()] + [Line2D([], [], color=INK, ls='dashed', lw=0.9)]
ax.legend(hl, [r'$T/J=0.05$', r'$T/J=0.01$', r'$T/J=0.005$', r'$T=0$'], loc='upper left', fontsize=6.3, handlelength=1.6, labelspacing=0.25)
c0 = fig.add_subplot(gs[0, 0]); c0.axis('off'); c0.text(0, 4.6, r'A. Magnetization $m_z$', transform=c0.transAxes, ha='left', va='bottom')

def heat(k, Z, letter, name, norm, ticks, labels):
    ax = fig.add_subplot(gs[1, k]); cax = fig.add_subplot(gs[0, k])
    pc = ax.pcolormesh(hs, T, Z, cmap=cmap, norm=norm, shading='auto', rasterized=True)
    ax.set_yscale('log'); ax.set(xlim=(0, 4), ylim=(0.005, 10), xlabel=r'$h/J$'); ax.set_xticks([0, 1, 2, 3, 4])
    cb = fig.colorbar(pc, cax=cax, orientation='horizontal', ticks=ticks); cax.xaxis.set_ticks_position('top')
    cb.ax.set_xticklabels(labels); cb.ax.tick_params(labelsize=6, length=1.5, pad=1); cb.outline.set_linewidth(0.5)
    cax.text(0, 4.6, r'%s. %s' % (letter, name), transform=cax.transAxes, ha='left', va='bottom')
    return ax
ax = heat(2, np.clip(CHI, 0, None), 'B', r'Susceptibility $\chi_m$', PowerNorm(0.6, vmin=0, vmax=1), [0, 0.5, 1], [r'$0$', r'$0.5$', r'$1$'])
ax.set_ylabel(r'Temperature $T/J$', labelpad=1)
ax = heat(3, np.clip(CV, 0, None), 'C', r'Heat capacity $C_v$', PowerNorm(1, vmin=0, vmax=0.5), [0, 0.25, 0.5], [r'$0$', r'$0.25$', r'$0.5$'])
ax.set_yticklabels([])

# D. crossover diagram
ax = fig.add_subplot(gs[1, 4]); cd = fig.add_subplot(gs[0, 4]); cd.axis('off')
cd.text(0, 4.6, r'D. Plateaus', transform=cd.transAxes, ha='left', va='bottom')
pcol = {0: PURPLE, 1/3: LPURPLE, 1/2: CORAL}
for mp, c in pcol.items():
    lo_ = dome(hs, T, M, CHI, mp, 1e-3, 0.02); hi_ = dome(hs, T, M, CHI, mp, 1e-2, 0.05)
    ok = ~np.isnan(hi_)
    if ok.sum() < 2:   # single field point: draw a short bar
        for j in np.nonzero(ok)[0]: ax.plot([hs[j]] * 2, [0.005, hi_[j]], color=c, lw=2.5, solid_capstyle='butt')
        continue
    x = hs[ok]; ytop = hi_[ok]; ybot = np.where(np.isnan(lo_[ok]), 0.005, lo_[ok])
    x = np.concatenate(([x[0] - 0.0125], x, [x[-1] + 0.0125])); ytop = np.concatenate(([0.005], ytop, [0.005])); ybot = np.concatenate(([0.005], ybot, [0.005]))
    ax.fill_between(x, 0.005, ybot, color=c, alpha=0.9, lw=0, step=None)
    ax.fill_between(x, ybot, ytop, color=c, alpha=0.35, lw=0)
ax.axhspan(0.003, 0.005, color=GRID, lw=0); ax.text(3.95, 0.0038, r'not reached', fontsize=5.8, color=GRAY, ha='right', va='center')
for hh, Ts in [(0.0, [0.0654, 0.0654, 0.0658]), (2.25, [0.0400, 0.0404, 0.0405])]:
    Tm = np.mean(Ts); ax.errorbar(hh + (0.05 if hh == 0 else 0), Tm, yerr=[[Tm - min(Ts)], [max(Ts) - Tm]], fmt='o', ms=2.8, color=INK, mfc='white', mew=0.7, elinewidth=0.7, capsize=1.2, zorder=5)
ax.plot([1.825], [0.0052], marker='v', ms=3.2, color=LPURPLE, zorder=5)
ax.text(0.5, 0.03, r'$m_z{=}0$' + '\n' + r'$s_0 \simeq \lambda/3$', fontsize=6, ha='left', va='center', linespacing=1.15)
ax.text(1.73, 0.0068, r'$\frac{1}{3}$', fontsize=6.5, ha='center', va='center')
ax.text(2.6, 0.011, r'$m_z{=}\frac{1}{2}$' + '\n' + r'$s_0 \simeq \frac{1}{6}\ln 2$', fontsize=6, ha='left', va='center', linespacing=1.15)
ax.text(2.0, 0.15, r'paramagnet', fontsize=7, ha='center', color=GRAY)
ax.set_yscale('log'); ax.set(xlim=(0, 4), ylim=(0.003, 0.3), xlabel=r'$h/J$'); ax.set_xticks([0, 1, 2, 3, 4])
ax.yaxis.tick_right(); ax.yaxis.set_label_position('right'); ax.set_ylabel(r'$T/J$', labelpad=1); ax.tick_params(axis='y', labelsize=6.5)
save(fig, 'Fig3_pd')
