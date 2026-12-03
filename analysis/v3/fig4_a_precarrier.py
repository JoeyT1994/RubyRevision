"""Fig. 4: stability and entropy of the plateaus (D = 96 heat-map data)."""
from astyle import *

hs, b, E, M, CV, S = load_heatmaps()
beta = b[1:]; M, S = M[1:], S[1:]

def depletion_gap(dm, lo=1e-6, hi=1e-3):
    """Activation gap from |m_z(T) - m_p| ~ exp(-Delta/T) in the window above the noise floor."""
    sgn = np.sign(dm[np.argmin(abs(beta - 150))])
    m = (beta > 8) & (sgn * dm > lo) & (sgn * dm < hi); idx = np.nonzero(m)[0]
    if len(idx) < 20: return np.nan, np.nan
    blk = max(np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1), key=len)
    p = np.polyfit(beta[blk], np.log(sgn * dm[blk]), 1)
    return -p[0], np.std(np.log(sgn * dm[blk]) - np.polyval(p, beta[blk]))
def gaps(sel, mp):
    out = []
    for j in np.nonzero(sel)[0]:
        fits = [depletion_gap(M[:, j] - mp, lo, hi) for lo, hi in [(1e-6, 1e-3), (3e-6, 3e-3), (1e-6, 3e-4)]]
        vals = [f[0] for f in fits if np.isfinite(f[0]) and f[1] < 0.1]
        if vals: out.append((hs[j], np.mean(vals), np.ptp(vals) / 2))
    return np.array(out)

C0, C0b, C12, C12b = plt.get_cmap('rocket')(0.25), plt.get_cmap('rocket')(0.45), plt.get_cmap('rocket')(0.62), plt.get_cmap('rocket')(0.78)
fig = plt.figure(figsize=(14, 10.5))
g = fig.add_gridspec(2, 4, height_ratios=[1, 0.85], width_ratios=[1.3, 0.22, 0.55, 0.55], hspace=0.5, wspace=0.1)
# ---------- A ----------
ax = fig.add_subplot(g[0, 0])
for h0, c in [(0.1, C0b), (0.3, C0)]:
    j = np.argmin(abs(hs - h0)); ax.semilogy(beta, np.abs(M[:, j]), color=c, label=r'$h = %gJ$' % h0)
for h0, c in [(2.25, C12), (2.45, C12b)]:
    j = np.argmin(abs(hs - h0)); ax.semilogy(beta, np.abs(M[:, j] - 0.5), color=c, label=r'$h = %gJ$' % h0)
ax.fill_between([0, 200], 1e-9, 1e-6, color='whitesmoke', zorder=0); ax.text(4, 2e-8, r'noise floor', ha='left', fontsize=fs - 4, color='gray')
ax.set(xlim=(0, 150), ylim=(1e-8, 0.3), xlabel=r'$\beta J$', ylabel=r'$|m_z - m_{\rm p}|$'); ax.set_yticks([1e-7, 1e-4, 1e-1])
ax.legend(loc='upper right', fontsize=fs - 4, ncol=2, columnspacing=0.8)
ax.set_title('Thermal Depletion'); label(ax, 'A', x=-0.2)
# ---------- B ----------
g0 = gaps((hs >= 0.1) & (hs <= 0.425), 0.0); g12 = gaps((hs >= 2.2) & (hs <= 2.5), 0.5)
a1 = fig.add_subplot(g[0, 2]); a2 = fig.add_subplot(g[0, 3], sharey=a1)
a1.errorbar(g0[:, 0], g0[:, 1], yerr=g0[:, 2], fmt='o', ms=9, color=C0, mec='k', mew=1, elinewidth=1.5, capsize=0)
a2.errorbar(g12[:, 0], g12[:, 1], yerr=g12[:, 2], fmt='s', ms=9, color=C12, mec='k', mew=1, elinewidth=1.5, capsize=0)
a1.set(xlim=(0, 0.46), ylim=(0, 0.25), ylabel=r'$\Delta/J$'); a1.set_xticks([0, 0.4])
a2.set(xlim=(2.17, 2.53)); a2.set_xticks([2.2, 2.5]); plt.setp(a2.get_yticklabels(), visible=False)
a1.text(0.06, 0.06, r'$m_z = 0$', transform=a1.transAxes, va='bottom', fontsize=fs - 3); a2.text(0.05, 0.95, r'$m_z = \frac{1}{2}$', transform=a2.transAxes, va='top', fontsize=fs - 3)
fig.text(0.8, 0.5, r'$h/J$', ha='center', va='top', fontsize=fs)
a1.text(1.05, 1.03, 'Gap', transform=a1.transAxes, ha='center', va='bottom', fontsize=fs + 2); label(a1, 'B', x=-0.55)
# ---------- C ----------
ax = fig.add_subplot(g[1, :])
for h1, h2 in [(0, 0.425), (1.8, 1.875), (2.2, 2.525)]: ax.axvspan(h1, h2, color='whitesmoke', lw=0)
ax.plot(hs, S[-1], color=CRIMSON, label=r'BP, $D = 96$')
for hh in ('0.0', '2.25'):
    r = load_run(128, hh, '200.0'); ax.plot(float(hh), r['s_lc'][-1], 'D', ms=10, color='white', mec='k', mew=1.8, zorder=5, label='Loop corrected, $D = 128$' if hh == '0.0' else None)
for y, lab, dy in [(S0_BETHE, r'$\lambda_{\rm B}/3$', -0.013), (S0_LC1, r'$\lambda_{\rm B}/3 + W_6$', 0.003), (np.log(2) / 6, r'$\frac{1}{6}\ln 2$', 0.003)]:
    ax.axhline(y, color=GREY, ls='--', lw=1.8); ax.text(4.04, y + dy, lab, fontsize=fs - 3, ha='left', va='bottom' if dy > 0 else 'bottom')
ax.text(0.21, 0.155, r'$0$', ha='center', fontsize=fs - 2); ax.text(1.84, 0.155, r'$\frac{1}{3}$', ha='center', fontsize=fs - 2); ax.text(2.36, 0.155, r'$\frac{1}{2}$', ha='center', fontsize=fs - 2)
ax.set(xlim=(0, 4), ylim=(0, 0.175), xlabel=r'$h/J$', ylabel=r'$s$'); ax.set_xticks([0, 1, 2, 3, 4])
ax.legend(loc='upper left', bbox_to_anchor=(0.12, 1.0), fontsize=fs - 4)
ax.set_title(r'Entropy Density at $T = 0.005J$'); label(ax, 'C', x=-0.085)
save(fig, 'Fig4_stab')
print('m=0 gaps', np.round(g0[:, :2], 3).tolist()); print('1/2 gaps', np.round(g12[:, :2], 3).tolist())
