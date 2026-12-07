"""Main-text plateau figure: A gaps across the m_z = 0 and 1/2 plateaus, B carrier spin, C entropy at T = 0.005J
(D = 96 heat-map data; D = 64, 128 two-field runs). The thermal depletion curves behind A are in the SM (sm_depletion.py)."""
from astyle import *
from scipy.optimize import brentq, least_squares
R = '/mnt/home/jtindall/ceph/Data/Ruby/Resubmission'

hs, b, E, M, CV, S = load_heatmaps()
beta = b[1:]; M, S = M[1:], S[1:]
FLOOR = 3e-7

def depletion_gap(dm, lo=1e-6, hi=1e-3):
    """Activation gap from |m_z(T) - m_p| ~ exp(-Delta/T) in the window above the noise floor."""
    sgn = np.sign(dm[np.argmin(abs(beta - 150))])
    m = (beta > 8) & (sgn * dm > lo) & (sgn * dm < hi); idx = np.nonzero(m)[0]
    if len(idx) < 20: return np.nan, np.nan
    blk = max(np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1), key=len)
    p = np.polyfit(beta[blk], np.log(sgn * dm[blk]), 1)
    return -p[0], np.std(np.log(sgn * dm[blk]) - np.polyval(p, beta[blk]))
def gaps0(sel):
    out = []
    for j in np.nonzero(sel)[0]:
        fits = [depletion_gap(M[:, j], lo, hi) for lo, hi in [(1e-6, 1e-3), (3e-6, 3e-3), (1e-6, 3e-4)]]
        vals = [f[0] for f in fits if np.isfinite(f[0]) and f[1] < 0.1]
        if vals: out.append((hs[j], np.mean(vals), np.ptp(vals) / 2))
    return np.array(out)
def two_exp(dm):
    """m_z - 1/2 = A_+ exp(-beta Delta_+) - A_- exp(-beta Delta_-): spin-up particles and spin-down holes."""
    m = (beta > 15) & (np.abs(dm) > FLOOR); m &= np.arange(len(beta)) <= np.nonzero(m)[0][-1]
    bb, y = beta[m], dm[m]; sc = np.arcsinh(y / FLOOR)
    f = lambda p: np.arcsinh((np.exp(p[0] - bb * p[1]) - np.exp(p[2] - bb * p[3])) / FLOOR) - sc
    best = min((least_squares(f, [np.log(0.05), d1, np.log(0.05), d2], bounds=([-20, 0, -20, 0], [5, 1, 5, 1]))
                for d1 in (0.03, 0.08, 0.15) for d2 in (0.03, 0.08, 0.15)), key=lambda r: r.cost)
    return best.x[1], best.x[3]
H12 = np.round(np.arange(2.2, 2.501, 0.025), 3)
G12 = np.array([two_exp(M[:, np.argmin(abs(hs - h))] - 0.5) for h in H12])
up = (H12 >= 2.35); dn = (H12 <= 2.4)                       # where each branch is resolved

C0, C12 = plt.get_cmap('rocket')(0.25), plt.get_cmap('rocket')(0.62)
fig = plt.figure(figsize=(19.5, 5.2))
G = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.1, 1.25], wspace=0.3)
gA = G[0].subgridspec(1, 2, wspace=0.12); gB = G[1].subgridspec(1, 2, width_ratios=[1.6, 1], wspace=0.12)
# ---------- A. gaps ----------
g0 = gaps0((hs >= 0.1) & (hs <= 0.425))
a1 = fig.add_subplot(gA[0]); a2 = fig.add_subplot(gA[1], sharey=a1)
x = np.linspace(0, 0.46, 10); a1.plot(x, 0.29 - x / 2, 'k--', lw=1.8, label=r'slope $= \pm\frac{1}{2}$'); a1.plot(x, 0.43 - x, color=GREY, ls=':', lw=2.2, label=r'slope $= -1$')
a1.errorbar(g0[:, 0], g0[:, 1], yerr=g0[:, 2], fmt='o', ms=10, color=C0, mec='k', mew=1, elinewidth=1.5, capsize=0)
a2.plot(H12[dn], G12[dn, 1], 's', ms=10, color=C12, mec='k', mew=1, label=r'$\downarrow$ holes')
a2.plot(H12[up], G12[up, 0], 's', ms=10, color='white', mec=C12, mew=2, label=r'$\uparrow$ particles')
a1.set(xlim=(0, 0.46), ylim=(0, 0.25), ylabel=r'$\Delta/J$'); a1.set_xticks([0, 0.2, 0.4])
a2.set(xlim=(2.17, 2.53)); a2.set_xticks([2.2, 2.35, 2.5]); a2.set_xticklabels([r'$2.2$', '', r'$2.5$']); plt.setp(a2.get_yticklabels(), visible=False)
a1.legend(loc='lower left', fontsize=fs - 5, handlelength=0.9, borderpad=0.2, labelspacing=0.12, handletextpad=0.3, borderaxespad=0.2)
eD = np.mean(G12[dn, 1] - H12[dn] / 2); eU = np.mean(G12[up, 0] + H12[up] / 2)      # intercepts at fixed slopes +-1/2
xx = np.linspace(2.17, 2.53, 10)
a2.plot(xx, eD + xx / 2, 'k--', lw=1.8, zorder=0); a2.plot(xx, eU - xx / 2, 'k--', lw=1.8, zorder=0)
a2.legend(loc='upper left', fontsize=fs - 4, handlelength=1.3, borderpad=0.3, labelspacing=0.2, handletextpad=0.3, ncol=1)
a1.set_title(r'$m_z = 0$', fontsize=fs - 2)
a2.set_title(r'$m_z = \frac{1}{2}$', fontsize=fs - 2)
a1.set_xlabel(r'$h/J$', x=1.04)
a1.text(1.06, 1.13, 'Gap', transform=a1.transAxes, ha='center', va='bottom', fontsize=fs + 2); label(a1, 'A', x=-0.42, y=1.13)
# ---------- B. carrier spin ----------
def s_ratio(B, h1, h2, m1, m2):
    f = lambda s: np.log(np.sinh(B * s * h2) / np.sinh(B * s * h1)) - np.log(m2 / m1)
    try: return brentq(f, 0.02, 3.0)
    except ValueError: return np.nan
def fresh(D, h, bt):
    d = np.load(f'{R}/Fresh_Chi{D}h{h}Beta0.0to{bt}_F32_2ndorder.npz'); return d['betas'], np.abs(d['bp_szs'])
c0 = fig.add_subplot(gB[0]); c1 = fig.add_subplot(gB[1], sharey=c0)
for y in (0.5, 4 / 7, 1.0):
    for ax in (c0, c1): ax.axhline(y, color=GREY, ls='--', lw=1.5, zorder=0)
for y, lab in ((4 / 7, r'$\frac{4}{7}$, dimer model'), (1.0, r'$1$, triplets')):
    c0.text(0.045, y + 0.012, lab, fontsize=fs - 4, va='bottom', ha='left', color='dimgray')
c1.text(2.326, 0.488, r'$\frac{1}{2}$, BP', fontsize=fs - 4, va='top', ha='right', color='dimgray')
for B, c in zip((30, 40, 50), rocket(3, 0.2, 0.65)):
    i = np.argmin(abs(beta - B)); x0, s0, x1, s1 = [], [], [], []
    for j in range(2, len(hs) - 2):
        if 0.05 <= hs[j] <= 0.35 and min(abs(M[i, j - 1]), abs(M[i, j + 1])) > 3e-6:
            x0.append(hs[j]); s0.append(s_ratio(B, hs[j - 1], hs[j + 1], abs(M[i, j - 1]), abs(M[i, j + 1])))
        if 2.175 <= hs[j] <= 2.325:
            y1, y2 = abs(M[i, j - 1] - 0.5), abs(M[i, j + 1] - 0.5)
            if min(y1, y2) > 3e-6: x1.append(hs[j]); s1.append(-(np.log(y2) - np.log(y1)) / (hs[j + 1] - hs[j - 1]) / B)
    c0.plot(x0, s0, '-', color=c, lw=2.6, label=r'$D = 96$, $\beta J = %d$' % B); c1.plot(x1, s1, '-', color=c, lw=2.6)
for D, mk, runs in ((64, 's', [((0.125, 0.175), '50.0'), ((0.225, 0.275), '45.0'), ((0.3, 0.35), '60.0')]), (128, 'D', [((0.125, 0.175), '50.0')])):
    for (h1, h2), bt in runs:
        u, v = fresh(D, h1, bt), fresh(D, h2, bt)
        c0.plot((h1 + h2) / 2, s_ratio(40, h1, h2, np.interp(40, *u), np.interp(40, *v)), mk, ms=11, color='white', mec='k', mew=1.8, zorder=5,
                label=(r'$D = %d$, $\beta J = 40$' % D) if h1 == 0.125 else None)
c0.set(xlim=(0.03, 0.37), ylim=(0.3, 1.1), ylabel=r'$s$'); c0.set_xticks([0.1, 0.2, 0.3]); c0.set_xlabel(r'$h/J$', x=0.81)
c0.legend(loc='center', bbox_to_anchor=(0.6, 0.625), fontsize=fs - 5, ncol=1, handlelength=1.4, labelspacing=0.2, borderpad=0.3)
c0.set_title(r'$m_z = 0$', fontsize=fs - 2)
c1.set(xlim=(2.16, 2.33)); c1.set_xticks([2.2, 2.3]); plt.setp(c1.get_yticklabels(), visible=False)
c1.set_title(r'$m_z = \frac{1}{2}$', fontsize=fs - 2)
c0.text(0.83, 1.13, 'Carrier Spin', transform=c0.transAxes, ha='center', va='bottom', fontsize=fs + 2); label(c0, 'B', x=-0.25, y=1.13)
# ---------- C. entropy ----------
ax = fig.add_subplot(G[2])
for h1, h2 in [(0, 0.425), (1.8, 1.875), (2.2, 2.525)]: ax.axvspan(h1, h2, color='whitesmoke', lw=0, zorder=0)
top = ax.secondary_xaxis('top'); top.set_xticks([0.21, 1.84, 2.36]); top.set_xticklabels([r'$m_z\!=\!0$', r'$\frac{1}{3}$', r'$\frac{1}{2}$'], fontsize=fs - 4); top.tick_params(length=0, pad=2)
for y, lab, dy in [(S0_BETHE, r'$\lambda_{\rm B}/3$', -0.007), (S0_LC1, r'$\lambda_{\rm B}/3 + W_6$', 0.007), (np.log(2) / 6, r'$\frac{1}{6}\ln 2$', 0.0)]:
    ax.axhline(y, color=GREY, ls='--', lw=1.5, zorder=1); ax.text(4.06, y + dy, lab, fontsize=fs - 3, ha='left', va='center', color='dimgray')
ax.plot(hs, S[-1], color=CRIMSON, lw=2.6, label=r'BP, $D = 96$')
for hh in ('0.0', '2.25'):
    r = load_run(128, hh, '200.0'); ax.plot(float(hh), r['s_lc'][-1], 'D', ms=11, color='white', mec='k', mew=1.8, zorder=5, label=r'Loop corr., $D = 128$' if hh == '0.0' else None)
ax.set(xlim=(0, 4), ylim=(0, 0.175), xlabel=r'$h/J$', ylabel=r'$s$'); ax.set_xticks([0, 1, 2, 3, 4]); ax.set_yticks([0, 0.05, 0.1, 0.15])
ax.legend(loc='upper right', bbox_to_anchor=(0.985, 0.985), fontsize=fs - 4, handlelength=1.3, borderpad=0.3)
ax.set_title(r'Entropy Density, $T = 0.005J$', pad=38); label(ax, 'C', x=-0.13, y=1.13)
save(fig, 'Fig4_stab')
print('m=0 gaps', np.round(g0[:, :2], 3).tolist())
print('1/2: holes', dict(zip(H12[dn], np.round(G12[dn, 1], 3))), 'particles', dict(zip(H12[up], np.round(G12[up, 0], 3))))
