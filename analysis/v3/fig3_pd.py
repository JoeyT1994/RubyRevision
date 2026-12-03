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

# D. crossover diagram: C_v maxima (lines) and plateaus (filled where m_z is locked and chi_m small)
from scipy.signal import find_peaks, savgol_filter
ax = fig.add_subplot(gs[1, 4]); cd = fig.add_subplot(gs[0, 4]); cd.axis('off')
cd.text(0, 4.6, r'D. Crossover diagram', transform=cd.transAxes, ha='left', va='bottom')
TLO = 0.005; lT = np.log(T)
def peakT(j, i):   # parabolic refinement of a C_v maximum in log T
    y = CV[i - 1:i + 2, j]; x = lT[i - 1:i + 2]; p = np.polyfit(x, y, 2); return np.exp(-p[1] / (2 * p[0]))
T1 = np.array([peakT(j, np.argmax(np.where(T > 0.2, CV[:, j], -1))) for j in range(len(hs))])
T1 = np.exp(savgol_filter(np.log(T1), 15, 2))
Tf = np.full(len(hs), np.nan)
for j in range(len(hs)):
    m = np.nonzero((T < 0.2) & (T > 0.006))[0]; pk, _ = find_peaks(CV[m, j], prominence=0.005)
    if len(pk): Tf[j] = peakT(j, m[pk[np.argmax(CV[m[pk], j])]])
# entropy-released region near m_z = 1/3 (s -> 0 below the C_v peak)
rel = (S[-1] < 0.01) & (hs > 1.7) & (hs < 2.1) & ~np.isnan(Tf)
xr = hs[rel]; ax.fill_between(np.r_[xr[0] - 0.0125, xr, xr[-1] + 0.0125], TLO, np.r_[TLO, Tf[rel], TLO], color=VLPURPLE, lw=0)
for mp, c in ((0, PURPLE), (1/2, CORAL)):
    top = dome(hs, T, M, CHI, mp, 1e-2, 0.05); ok = ~np.isnan(top); x = hs[ok]; y = top[ok]
    if x[0] > 0: x, y = np.r_[x[0] - 0.0125, x], np.r_[TLO, y]
    ax.fill_between(np.r_[x, x[-1] + 0.0125], TLO, np.r_[y, TLO], color=c, lw=0)
ax.plot(hs, T1, color=GRAY, lw=1.0)
ax.axhspan(0.0035, TLO, color=GRID, lw=0)
ax.text(2.0, 1.9, r'paramagnet', fontsize=6.5, ha='center', va='center', color=GRAY)
ax.text(3.95, T1[-1] * 0.62, r'$T_1$', fontsize=6.5, ha='right', va='center', color=GRAY)
ax.text(0.5, 0.045, r'$m_z{=}0$' + '\n' + r'$s_0{\simeq}\lambda/3$', fontsize=6, ha='left', va='center', linespacing=1.1)
ax.text(1.95, 0.021, r'$\frac{1}{3}$' + '\n' + r'$s_0{\simeq}0$', fontsize=6, ha='center', va='center', linespacing=1.1)
ax.text(2.58, 0.03, r'$m_z{=}\frac{1}{2}$' + '\n' + r'$s_0{\simeq}\frac{1}{6}\ln 2$', fontsize=6, ha='left', va='center', linespacing=1.1)
for x0 in (1.2, 3.2): ax.text(x0, 0.0075, r'$\chi_m > 0$', fontsize=5.8, ha='center', va='center', color=GRAY)
ax.set_yscale('log'); ax.set(xlim=(0, 4), ylim=(0.0035, 2.5), xlabel=r'$h/J$'); ax.set_xticks([0, 1, 2, 3, 4])
ax.yaxis.tick_right(); ax.yaxis.set_label_position('right'); ax.set_ylabel(r'$T/J$', labelpad=1); ax.tick_params(axis='y', labelsize=6.5)
save(fig, 'Fig3_pd')
