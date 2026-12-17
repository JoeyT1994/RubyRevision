"""Fig. 4: stability, carrier spin and entropy of the plateaus (D = 96 heat-map data; D = 64, 128 two-field runs)."""
from astyle import *
from scipy.optimize import brentq
R = '/mnt/home/jtindall/ceph/Data/Ruby/Resubmission'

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
fig = plt.figure(figsize=(28, 5.8))
G = fig.add_gridspec(1, 4, width_ratios=[1.0, 0.8, 1.05, 1.25], wspace=0.3)
g = {'A': G[0], 'B': G[1].subgridspec(1, 2, wspace=0.08), 'C': G[2].subgridspec(1, 2, width_ratios=[1.6, 1], wspace=0.06), 'D': G[3]}
# ---------- A ----------
ax = fig.add_subplot(g['A'])
for h0, c in [(0.1, C0b), (0.3, C0)]:
    j = np.argmin(abs(hs - h0)); ax.semilogy(beta, np.abs(M[:, j]), color=c, label=r'$h = %gJ$' % h0)
for h0, c in [(2.25, C12), (2.45, C12b)]:
    j = np.argmin(abs(hs - h0)); ax.semilogy(beta, np.abs(M[:, j] - 0.5), color=c, label=r'$h = %gJ$' % h0)
ax.fill_between([0, 200], 1e-9, 1e-6, color='whitesmoke', zorder=0); ax.text(4, 2e-8, r'noise floor', ha='left', fontsize=fs - 4, color='gray')
ax.set(xlim=(0, 150), ylim=(1e-8, 0.3), xlabel=r'$\beta J$', ylabel=r'$|m_z - m_{\rm p}|$'); ax.set_yticks([1e-7, 1e-4, 1e-1])
ax.legend(loc='upper right', fontsize=fs - 5, ncol=2, columnspacing=0.6, handlelength=1.3)
ax.set_title('Thermal Depletion'); label(ax, 'A', x=-0.22)
# ---------- B ----------
g0 = gaps((hs >= 0.1) & (hs <= 0.425), 0.0); g12 = gaps((hs >= 2.2) & (hs <= 2.5), 0.5)
a1 = fig.add_subplot(g['B'][0]); a2 = fig.add_subplot(g['B'][1], sharey=a1)
a1.errorbar(g0[:, 0], g0[:, 1], yerr=g0[:, 2], fmt='o', ms=9, color=C0, mec='k', mew=1, elinewidth=1.5, capsize=0)
a2.errorbar(g12[:, 0], g12[:, 1], yerr=g12[:, 2], fmt='s', ms=9, color=C12, mec='k', mew=1, elinewidth=1.5, capsize=0)
a1.set(xlim=(0, 0.46), ylim=(0, 0.25), ylabel=r'$\Delta/J$'); a1.set_xticks([0, 0.4])
a2.set(xlim=(2.17, 2.53)); a2.set_xticks([2.2, 2.5]); plt.setp(a2.get_yticklabels(), visible=False)
x = np.linspace(0, 0.46, 10); a1.plot(x, 0.29 - x / 2, 'k--', lw=1.8, label=r'$E_m - \frac{h}{2}$'); a1.plot(x, 0.43 - x, color=GREY, ls=':', lw=2.2, label=r'$\Delta_t - h$')
a1.legend(loc='lower left', fontsize=fs - 6, handlelength=1.3, borderpad=0.3, labelspacing=0.2)
a1.text(0.95, 0.95, r'$m_z = 0$', transform=a1.transAxes, va='top', ha='right', fontsize=fs - 3); a2.text(0.05, 0.95, r'$m_z = \frac{1}{2}$', transform=a2.transAxes, va='top', fontsize=fs - 3)
a1.set_xlabel(r'$h/J$', x=1.04)
a1.text(1.05, 1.03, 'Gap', transform=a1.transAxes, ha='center', va='bottom', fontsize=fs + 2); label(a1, 'B', x=-0.45)
# ---------- C: carrier spin ----------
def s_ratio(B, h1, h2, m1, m2):
    f = lambda s: np.log(np.sinh(B * s * h2) / np.sinh(B * s * h1)) - np.log(m2 / m1)
    try: return brentq(f, 0.02, 3.0)
    except ValueError: return np.nan
def fresh(D, h, bt):
    d = np.load(f'{R}/Fresh_Chi{D}h{h}Beta0.0to{bt}_F32_2ndorder.npz'); return d['betas'], np.abs(d['bp_szs'])
c0 = fig.add_subplot(g['C'][0]); c1 = fig.add_subplot(g['C'][1], sharey=c0)
for B, c in zip((30, 40, 50), rocket(3, 0.2, 0.65)):
    i = np.argmin(abs(beta - B)); x0, s0, x1, s1 = [], [], [], []
    for j in range(2, len(hs) - 2):
        if 0.05 <= hs[j] <= 0.35 and min(abs(M[i, j - 1]), abs(M[i, j + 1])) > 3e-6:
            x0.append(hs[j]); s0.append(s_ratio(B, hs[j - 1], hs[j + 1], abs(M[i, j - 1]), abs(M[i, j + 1])))
        if 2.175 <= hs[j] <= 2.325:
            y1, y2 = abs(M[i, j - 1] - 0.5), abs(M[i, j + 1] - 0.5)
            if min(y1, y2) > 3e-6: x1.append(hs[j]); s1.append(-(np.log(y2) - np.log(y1)) / (hs[j + 1] - hs[j - 1]) / B)
    c0.plot(x0, s0, '-', color=c, label=r'$D = 96$, $\beta J = %d$' % B); c1.plot(x1, s1, '-', color=c)
for D, mk, runs in ((64, 's', [((0.125, 0.175), '50.0'), ((0.225, 0.275), '45.0'), ((0.3, 0.35), '60.0')]), (128, 'D', [((0.125, 0.175), '50.0')])):
    for (h1, h2), bt in runs:
        u, v = fresh(D, h1, bt), fresh(D, h2, bt)
        c0.plot((h1 + h2) / 2, s_ratio(40, h1, h2, np.interp(40, *u), np.interp(40, *v)), mk, ms=11, color='white', mec='k', mew=1.8, zorder=5,
                label=(r'$D = %d$, $\beta J = 40$' % D) if h1 == 0.125 else None)
for ax in (c0, c1):
    for y in (0.5, 4 / 7, 1.0): ax.axhline(y, color=GREY, ls='--', lw=1.5, zorder=0)
for y, lab in ((0.47, r'$\frac{1}{2}$'), (0.6, r'$\frac{4}{7}$'), (1.0, r'$1$')): c1.text(2.336, y, lab, va='center', ha='left', fontsize=fs - 3)
c0.set(xlim=(0.03, 0.37), ylim=(0.2, 1.1), ylabel=r'$s$'); c0.set_xticks([0.1, 0.2, 0.3]); c0.legend(loc='upper left', fontsize=fs - 6, ncol=1, handlelength=1.3, labelspacing=0.2, borderpad=0.3)
c0.text(0.97, 0.05, r'$m_z = 0$', transform=c0.transAxes, ha='right', va='bottom', fontsize=fs - 3)
c1.set(xlim=(2.16, 2.33)); c0.set_xlabel(r'$h/J$', x=0.81); c1.set_xticks([2.2, 2.3]); plt.setp(c1.get_yticklabels(), visible=False)
c1.text(0.05, 0.05, r'$m_z = \frac{1}{2}$', transform=c1.transAxes, va='bottom', fontsize=fs - 3)
c0.text(0.81, 1.03, 'Carrier Spin', transform=c0.transAxes, ha='center', va='bottom', fontsize=fs + 2); label(c0, 'C', x=-0.3)
# ---------- D ----------
ax = fig.add_subplot(g['D'])
for h1, h2 in [(0, 0.425), (1.8, 1.875), (2.2, 2.525)]: ax.axvspan(h1, h2, color='whitesmoke', lw=0)
ax.plot(hs, S[-1], color=CRIMSON, label=r'BP, $D = 96$')
for hh in ('0.0', '2.25'):
    r = load_run(128, hh, '200.0'); ax.plot(float(hh), r['s_lc'][-1], 'D', ms=10, color='white', mec='k', mew=1.8, zorder=5, label='Loop corr., $D = 128$' if hh == '0.0' else None)
for y, lab, dy in [(S0_BETHE, r'$\lambda_{\rm B}/3$', -0.013), (S0_LC1, r'$\lambda_{\rm B}/3 + W_6$', 0.003), (np.log(2) / 6, r'$\frac{1}{6}\ln 2$', 0.003)]:
    ax.axhline(y, color=GREY, ls='--', lw=1.8); ax.text(4.04, y + dy, lab, fontsize=fs - 3, ha='left', va='bottom' if dy > 0 else 'bottom')
ax.text(0.21, 0.155, r'$0$', ha='center', fontsize=fs - 2); ax.text(1.84, 0.155, r'$\frac{1}{3}$', ha='center', fontsize=fs - 2); ax.text(2.36, 0.155, r'$\frac{1}{2}$', ha='center', fontsize=fs - 2)
ax.set(xlim=(0, 4), ylim=(0, 0.175), xlabel=r'$h/J$', ylabel=r'$s$'); ax.set_xticks([0, 1, 2, 3, 4])
ax.legend(loc='upper left', bbox_to_anchor=(0.62, 1.0), fontsize=fs - 7, handlelength=1.3, borderpad=0.3)
ax.set_title(r'Entropy Density at $T = 0.005J$'); label(ax, 'D', x=-0.16)
save(fig, 'Fig4_stab')
print('m=0 gaps', np.round(g0[:, :2], 3).tolist()); print('1/2 gaps', np.round(g12[:, :2], 3).tolist())
