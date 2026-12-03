"""Fig. 3: A magnetization, B susceptibility, C heat capacity heat maps (D = 96), D finite temperature phase diagram."""
from astyle import *
from scipy.signal import find_peaks, savgol_filter

hs, b, E, M, CV, S = load_heatmaps()
T = 1 / b[1:]; M, CV, S = M[1:], CV[1:], S[1:]
CHI = np.gradient(M, hs, axis=1, edge_order=2)
TLO = 0.005

def dome(mp, delta=1e-2, chic=0.05):
    """Highest T at which |m_z - m_p| < delta and chi_m < chic at that and all lower T (nan if not at T = TLO)."""
    out = np.full(len(hs), np.nan)
    for j in range(len(hs)):
        ok = (np.abs(M[:, j] - mp) < delta) & (np.abs(CHI[:, j]) < chic)
        if not ok[-1]: continue
        bad = np.nonzero(~ok)[0]; out[j] = T[bad[-1] + 1] if len(bad) else T[0]
    return out
lT = np.log(T)
def peakT(j, i):
    y = CV[i - 1:i + 2, j]; x = lT[i - 1:i + 2]; p = np.polyfit(x, y, 2); return np.exp(-p[1] / (2 * p[0]))
T1 = np.exp(savgol_filter(np.log([peakT(j, np.argmax(np.where(T > 0.2, CV[:, j], -1))) for j in range(len(hs))]), 15, 2))
Tf = np.full(len(hs), np.nan)
for j in range(len(hs)):
    m = np.nonzero((T < 0.2) & (T > 0.006))[0]; pk, _ = find_peaks(CV[m, j], prominence=0.005)
    if len(pk): Tf[j] = peakT(j, m[pk[np.argmax(CV[m[pk], j])]])

fig = plt.figure(figsize=(24, 6.4))
g = fig.add_gridspec(2, 4, height_ratios=[0.06, 1], hspace=0.08, wspace=0.3, width_ratios=[1.15, 1, 1, 1])
# ---------- A. magnetization ----------
ax = fig.add_subplot(g[1, 1])
gh = np.round(np.arange(0.01, 4.001, 0.01), 2)
gm = np.array([-np.load(f'{ROOT}/GroundStateResults/Chi12hz{h}.npz')['bp_mag'] for h in gh]).real
iT = {t: np.argmin(abs(T - t)) for t in (0.05, 0.01, 0.005)}
for t, c in zip(iT, ['lightgray', 'gray', 'black']): ax.plot(hs, M[iT[t]], color=c, label=r'$T/J = %g$' % t)
ax.plot(gh, gm, color='red', ls=':', label=r'$T = 0$')
ax.set(xlim=(0, 4), ylim=(0, 1), xlabel=r'$h/J$', ylabel=r'$m_z$'); ax.set_xticks([0, 1, 2, 3, 4])
ax.set_yticks([0, 1/3, 1/2, 2/3, 1]); ax.set_yticklabels([r'$0$', r'$\frac{1}{3}$', r'$\frac{1}{2}$', r'$\frac{2}{3}$', r'$1$'])
ax.legend(loc='lower right', fontsize=fs - 4)
ca = fig.add_subplot(g[0, 1]); ca.axis('off'); ca.set_title('Magnetization', pad=34); label(ca, 'B', x=-0.16, y=2.2)
zoombox(ax, 1.7, 2.6, 0.29, 0.56)
ia = inset(ax, [0.2, 0.6, 0.42, 0.36])
for t, c in zip(iT, ['lightgray', 'gray', 'black']): ia.plot(hs, M[iT[t]], color=c, lw=2.2)
ia.plot(gh, gm, color='red', ls=':', lw=2.2); ia.set(xlim=(1.7, 2.6), ylim=(0.29, 0.56)); ia.set_xticks([]); ia.set_yticks([1/3, 1/2]); ia.set_yticklabels([r'$\frac{1}{3}$', r'$\frac{1}{2}$'])

# ---------- B, C. heat maps ----------
def heat(k, Z, cmap, norm, ticks, labels, name, letter):
    ax = fig.add_subplot(g[1, k]); cax = fig.add_subplot(g[0, k])
    pc = ax.pcolormesh(hs, T, Z, cmap=cmap, norm=norm, shading='auto', rasterized=True)
    ax.set_yscale('log'); ax.set(xlim=(0, 4), ylim=(TLO, 10), xlabel=r'$h/J$'); ax.set_xticks([0, 1, 2, 3, 4])
    cb = fig.colorbar(pc, cax=cax, orientation='horizontal', ticks=ticks); cb.ax.set_xticklabels(labels)
    cax.xaxis.set_ticks_position('top'); cb.ax.tick_params(labelsize=fs - 3)
    cax.set_title(name, pad=34); label(cax, letter, x=-0.16, y=2.2)
    return ax
ax = heat(2, np.clip(CHI, 0, None), rocket_cmap(5, 250), PowerNorm(0.7, vmin=0, vmax=1), [0, 0.5, 1], [r'$0$', r'$0.5$', r'$1$'], r'Susceptibility $\chi_m$', 'C')
ax.set_ylabel(r'Temperature $T/J$')
heat(3, np.clip(CV, 0, None), rocket_cmap(10, 250), PowerNorm(1, vmin=0, vmax=0.5), [0, 0.25, 0.5], [r'$0$', r'$0.25$', r'$0.5$'], 'Heat Capacity', 'D')

# ---------- A. phase diagram on the entropy density: plateau domes and the Schottky line T_1 ----------
ax = fig.add_subplot(g[1, 0]); cd = fig.add_subplot(g[0, 0])
pc = ax.pcolormesh(hs, T, np.clip(S, 0, None), cmap=rocket_cmap(10, 230), norm=PowerNorm(0.5, vmin=0, vmax=np.log(2)), shading='auto', rasterized=True)
cb = fig.colorbar(pc, cax=cd, orientation='horizontal', ticks=[0, np.log(2) / 6, np.log(2)])
cb.ax.set_xticklabels([r'$0$', r'$\frac{1}{6}\ln 2$', r'$\ln 2$']); cd.xaxis.set_ticks_position('top'); cb.ax.tick_params(labelsize=fs - 3)
cd.set_title(r'Phase Diagram, entropy $s$', pad=22); label(cd, 'A', x=-0.16, y=2.2)
LC = 'white'
for mp in (0, 0.5):
    top = dome(mp); ok = ~np.isnan(top); x, y = hs[ok], top[ok]
    if x[0] > 0: x, y = np.r_[x[0] - 0.0125, x], np.r_[TLO, y]
    x, y = np.r_[x, x[-1] + 0.0125], np.r_[y, TLO]
    ax.plot(x, y, color=LC, lw=2.5)
ax.plot(hs, T1, color=LC, lw=2.5, ls='--')
ax.fill_between([0, 4], 0.003, TLO, color='lightgray', lw=0)
ax.text(2, 2.6, r'Paramagnet', fontsize=fs - 3, ha='center', va='center', color='k')
ax.text(3.95, T1[-1] * 0.7, r'$T_1$', fontsize=fs - 2, ha='right', va='top', color=LC)
lk = dict(arrowprops=dict(arrowstyle='-', color=LC, lw=1.4), fontsize=fs - 3, ha='left', va='center', color=LC)
ax.annotate(r'$m_z = 0$ plateau', xy=(0.2, 0.03), xytext=(0.6, 0.09), **lk)
ax.annotate(r'$m_z = \frac{1}{2}$ plateau', xy=(2.42, 0.022), xytext=(2.5, 0.09), **lk)
ax.annotate(r'$m_z = \frac{1}{3}$', xy=(1.83, 0.0052), xytext=(1.2, 0.016), **lk)
ax.text(3.95, 0.004, r'unresolved', fontsize=fs - 5, ha='right', va='center', color='dimgray')
ax.set_ylabel(r'Temperature $T/J$'); ax.set_yscale('log'); ax.set(xlim=(0, 4), ylim=(0.003, 4), xlabel=r'$h/J$'); ax.set_xticks([0, 1, 2, 3, 4])
save(fig, 'Fig3_pd')
