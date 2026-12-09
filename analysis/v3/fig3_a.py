"""Fig. 3: A finite temperature phase diagram on the entropy, B magnetization, C susceptibility and D heat capacity (D = 96).
Plateau domes: |m_z - m_p| < 1e-2 and chi_m < 0.1 at that and all lower temperatures. T_1: high temperature C_v maximum."""
from astyle import *
from scipy.signal import savgol_filter
from matplotlib.colors import LogNorm

hs, b, E, M, CV, S = load_heatmaps()
T = 1 / b[1:]; M, CV, S = M[1:], CV[1:], S[1:]
CHI = np.gradient(M, hs, axis=1, edge_order=2)
TLO, THI = 0.005, 3.0
PLATEAUS = (0, 1 / 3, 0.5)

def dome(mp, delta=1e-2, chic=0.1):
    """Highest T at which |m_z - m_p| < delta and chi_m < chic at that and all lower T (nan if not at T = TLO)."""
    out = np.full(len(hs), np.nan)
    for j in range(len(hs)):
        ok = (np.abs(M[:, j] - mp) < delta) & (np.abs(CHI[:, j]) < chic)
        if not ok[-1]: continue
        bad = np.nonzero(~ok)[0]; out[j] = T[bad[-1] + 1] if len(bad) else T[0]
    return out
def outline(mp):
    top = dome(mp); ok = ~np.isnan(top); x, y = hs[ok], top[ok]
    x, y = np.r_[x[0] - 0.0125, x, x[-1] + 0.0125], np.r_[TLO, y, TLO]
    if x[0] < 0: x, y = x[1:], y[1:]
    return x, y
DOMES = {mp: outline(mp) for mp in PLATEAUS}
lT = np.log(T)
def peakT(j, i):
    y = CV[i - 1:i + 2, j]; x = lT[i - 1:i + 2]; p = np.polyfit(x, y, 2); return np.exp(-p[1] / (2 * p[0]))
T1 = np.exp(savgol_filter(np.log([peakT(j, np.argmax(np.where(T > 0.2, CV[:, j], -1))) for j in range(len(hs))]), 15, 2))

fig = plt.figure(figsize=(19.5, 5.6))
g = fig.add_gridspec(2, 4, height_ratios=[0.055, 1], hspace=0.09, wspace=0.36, width_ratios=[1.25, 1, 1, 1])
def cbar(k, pc, ticks, labels, name, letter):
    cax = fig.add_subplot(g[0, k]); cb = fig.colorbar(pc, cax=cax, orientation='horizontal', ticks=ticks)
    cb.ax.set_xticklabels(labels); cb.ax.minorticks_off(); cax.xaxis.set_ticks_position('top'); cb.ax.tick_params(labelsize=fs - 3)
    cax.set_title(name, pad=40); label(cax, letter, x=-0.22, y=2.6)
def frame(ax):
    ax.set_yscale('log'); ax.set(xlim=(0, 4), ylim=(TLO, THI), xlabel=r'$h/J$'); ax.set_xticks([0, 1, 2, 3, 4])
def domes(ax, **kw):
    for mp in PLATEAUS: ax.plot(*DOMES[mp], **kw)

# ---------- A. phase diagram on the entropy density ----------
ax = fig.add_subplot(g[1, 0])
pc = ax.pcolormesh(hs, T, np.clip(S, 0, None), cmap=rocket_cmap(10, 230), norm=PowerNorm(0.5, vmin=0, vmax=np.log(2)), shading='auto', rasterized=True)
cbar(0, pc, [0, np.log(2) / 6, np.log(2)], [r'$0$', r'$\frac{1}{6}\ln 2$', r'$\ln 2$'], r'Phase Diagram, entropy $s$', 'A')
LC = 'white'
domes(ax, color=LC, lw=2.5); ax.plot(hs, T1, color=LC, lw=2.5, ls='--')
for mp in PLATEAUS: ax.fill_between(*DOMES[mp], TLO, color=LC, alpha=0.2, lw=0)
ax.text(2, 1.8, r'Paramagnet', fontsize=fs - 3, ha='center', va='center', color='k')
ax.text(3.95, T1[-1] * 0.7, r'$T_1$', fontsize=fs - 2, ha='right', va='top', color=LC)
ax.text(1.3, 0.2, 'Simplex Liquids', fontsize=fs - 2, ha='center', va='center', color=LC)
lk = dict(arrowprops=dict(arrowstyle='-|>', mutation_scale=16, color=LC, lw=1.5, shrinkA=6, shrinkB=1), color=LC)
for xy in ((0.33, 0.045), (2.33, 0.045)):
    ax.annotate('', xy=xy, xytext=(1.3, 0.155), **lk)
pk = dict(fontsize=fs - 3, va='center', color=LC)
ax.text(0.5, 0.0115, r'$m_z = 0$', ha='left', **pk)
ax.text(2.6, 0.0115, r'$m_z = \frac{1}{2}$', ha='left', **pk)
ax.annotate(r'$m_z = \frac{1}{3}$', xy=(1.8, 0.0062), xytext=(1.0, 0.0062), ha='center', arrowprops=dict(arrowstyle='-|>', mutation_scale=12, color=LC, lw=1.2, shrinkA=4, shrinkB=2), **pk)
frame(ax); ax.set_ylabel(r'Temperature $T/J$')

# ---------- B. magnetization ----------
ax = fig.add_subplot(g[1, 1]); cax = fig.add_subplot(g[0, 1]); cax.axis('off'); cax.set_title('Magnetization', pad=40); label(cax, 'B', x=-0.22, y=2.6)
gh = np.round(np.arange(0.01, 4.001, 0.01), 2)
gm = np.array([-np.load(f'{ROOT}/GroundStateResults/Chi12hz{h}.npz')['bp_mag'] for h in gh]).real
for y in (1 / 3, 0.5, 2 / 3): ax.axhline(y, color=GREY, lw=1.2, ls='--', zorder=0)
TS = (0.05, 0.02, 0.005)
for t, c in zip(TS, rocket(3, 0.7, 0.15)): ax.plot(hs, M[np.argmin(abs(T - t))], color=c, lw=2.6, label=r'$T = %gJ$' % t)
ax.plot(gh, gm, color='k', ls=':', lw=2.2, label=r'$T = 0$')
ax.set(xlim=(0, 4), ylim=(0, 1), xlabel=r'$h/J$', ylabel=r'$m_z$'); ax.set_xticks([0, 1, 2, 3, 4])
ax.set_yticks([0, 1/3, 1/2, 2/3, 1]); ax.set_yticklabels([r'$0$', r'$\frac{1}{3}$', r'$\frac{1}{2}$', r'$\frac{2}{3}$', r'$1$'])
ax.legend(loc='lower right', fontsize=fs - 4, handlelength=1.0, borderpad=0.25, labelspacing=0.15, handletextpad=0.4, borderaxespad=0.3)
ia = inset(ax, [0.1, 0.6, 0.47, 0.36])
for t, c in zip(TS, rocket(3, 0.7, 0.15)): ia.plot(hs, M[np.argmin(abs(T - t))], color=c, lw=2.2)
ia.plot(gh, gm, color='k', ls=':', lw=2.0)
for y in (1 / 3, 0.5): ia.axhline(y, color=GREY, lw=1.0, ls='--', zorder=0)
ia.set(xlim=(1.7, 2.6), ylim=(0.3, 0.53)); ia.set_xticks([1.8, 2.2, 2.6]); ia.set_yticks([1/3, 1/2]); ia.set_yticklabels([r'$\frac{1}{3}$', r'$\frac{1}{2}$'])
ia.tick_params(labelsize=fs - 3)

# ---------- C, D. heat maps, log colour scale, with the plateau domes ----------
def heat(k, Z, vmax, ticks, labels, name, letter):
    ax = fig.add_subplot(g[1, k])
    pc = ax.pcolormesh(hs, T, np.clip(Z, 0, vmax), cmap=rocket_cmap(5, 250), vmin=0, vmax=vmax, shading='auto', rasterized=True)
    cbar(k, pc, ticks, labels, name, letter); frame(ax)
    domes(ax, color='white', lw=1.6, ls='--'); ax.plot(hs, T1, color='white', lw=1.6, ls='--')
    return ax
ax = heat(2, CHI, 0.6, [0, 0.3, 0.6], [r'$0$', r'$0.3$', r'$\geq 0.6$'], r'Susceptibility $\chi_m$', 'C')
ax.set_ylabel(r'Temperature $T/J$')
heat(3, CV, 0.4, [0, 0.2, 0.4], [r'$0$', r'$0.2$', r'$\geq 0.4$'], r'Heat Capacity $C_v$', 'D')
save(fig, 'Fig3_pd')
for mp in PLATEAUS:
    x, y = DOMES[mp]; print(f'm_p = {mp:.3f}: h = {x[1]:.3f}-{x[-2]:.3f}, top T = {y.max():.4f}')
