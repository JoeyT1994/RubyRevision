from gstyle import *
from plateaus import *
from matplotlib.lines import Line2D
setup()
hs, beta, T, M, CHI, CV, S = load_grid()

fig = plt.figure(figsize=(COL, 3.1))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.85], width_ratios=[1.15, 0.28, 0.5, 0.62], hspace=0.62, wspace=0.12)
# A. thermal depletion of the plateaus
ax = fig.add_subplot(gs[0, 0:1])
for h0, c in [(0.1, LPURPLE), (0.3, PURPLE)]:
    j = np.argmin(abs(hs - h0)); ax.semilogy(beta, np.abs(M[:, j]), color=c, lw=1.1)
for h0, c in [(2.25, CORAL), (2.45, '#d9534f')]:
    j = np.argmin(abs(hs - h0)); ax.semilogy(beta, np.abs(M[:, j] - 0.5), color=c, lw=1.1)
ax.axhspan(1e-9, 1e-6, color=GRID, lw=0)
ax.set(xlim=(0, 150), ylim=(1e-8, 0.2), xlabel=r'$\beta J$'); ax.set_yticks([1e-7, 1e-4, 1e-1])
title(ax, 'A', r'$|m_z - m_{\rm p}|$')
# B. activation gaps across the plateaus (fits with rms < 0.1 in ln|m - m_p|)
def gaps(sel, mp):
    out = []
    for j in np.nonzero(sel)[0]:
        fits = [depletion_gap(beta, M[:, j] - mp, lo, hi) for lo, hi in [(1e-6, 1e-3), (3e-6, 3e-3), (1e-6, 3e-4)]]
        vals = [f[0] for f in fits if np.isfinite(f[0]) and f[1] < 0.1]
        if vals: out.append((hs[j], np.mean(vals), np.ptp(vals) / 2))
    return np.array(out)
g0 = gaps((hs >= 0.1) & (hs <= 0.425), 0.0)
g12 = gaps((hs >= 2.2) & (hs <= 2.5), 0.5)
axb1 = fig.add_subplot(gs[0, 2]); axb2 = fig.add_subplot(gs[0, 3], sharey=axb1)
axb1.errorbar(g0[:, 0], g0[:, 1], yerr=g0[:, 2], fmt='o', ms=2.4, color=PURPLE, elinewidth=0.7, capsize=0)
axb2.errorbar(g12[:, 0], g12[:, 1], yerr=g12[:, 2], fmt='s', ms=2.4, color=CORAL, elinewidth=0.7, capsize=0)
axb1.set(xlim=(0, 0.45), ylim=(0, 0.25)); axb1.set_xticks([0, 0.4]); axb1.set_xticklabels([r'$0$', r'$0.4$'])
axb2.set(xlim=(2.17, 2.53)); axb2.set_xticks([2.2, 2.5]); axb2.set_xticklabels([r'$2.2$', r'$2.5$'])
plt.setp(axb2.get_yticklabels(), visible=False)
axb1.set_title(r'B. Gap $\Delta/J$', loc='left')
fig.text(0.80, 0.515, r'$h/J$', ha='center', va='top')
# C. residual entropy across the field range
ax = fig.add_subplot(gs[1, :])
for h1, h2 in [(0, 0.425), (1.8, 1.875), (2.2, 2.525)]: ax.axvspan(h1, h2, color=GRID, lw=0)
ax.plot(hs, S[-1], color=PURPLE, lw=1.1)
for hh, D, bm in [('0.0', 128, '200.0'), ('2.25', 128, '200.0')]:
    r = load_run(D, hh, bm); ax.plot(float(hh), r['s_lc'][-1], 'D', ms=3.2, color=INK, mfc='white', mew=0.8, zorder=5)
for y, lab, dy in [(S0_BETHE, r'$\lambda_{\rm B}/3$', -0.012), (S0_LC1, r'$+$hex.', 0.004), (np.log(2) / 6, r'$\frac{1}{6}\ln 2$', -0.004)]:
    ax.axhline(y, color=REF, ls=':', lw=0.9); ax.text(4.05, y + dy, lab, color=REF, fontsize=6.3, ha='left')
ax.set(xlim=(0, 4), ylim=(0, 0.17), xlabel=r'$h/J$'); ax.set_xticks([0, 1, 2, 3, 4])
title(ax, 'C', r'Entropy density $s$ at $T=0.005J$')
hl = [Line2D([], [], color=PURPLE, marker='o', ls='', ms=3), Line2D([], [], color=CORAL, marker='s', ls='', ms=3), Line2D([], [], color=INK, marker='D', ls='', ms=3, mfc='white')]
toplegend(fig, hl, [r'$m_z=0$', r'$m_z=\frac{1}{2}$', r'Loop corr., $D{=}128$'], ncol=3, y=0.98)
save(fig, 'Fig4_stab')
print('m=0 gaps', np.round(g0[:, :2], 3).tolist()); print('1/2 gaps', np.round(g12[:, :2], 3).tolist())
