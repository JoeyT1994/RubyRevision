"""Draft figure: spin s of the thermal magnetization carriers across the m_z = 0 and 1/2 plateaus, D = 64, 96, 128.
s from two-field ratios at fixed beta (m_z = 0: m ~ sinh(beta s h); 1/2 plateau lower side: s = -(1/beta) dln|m - 1/2|/dh).
Mass action (BP) gives 1/2, the 2D dimer liquid 4/7, bound triplets 1."""
from astyle import *
from scipy.optimize import brentq
R = '/mnt/home/jtindall/ceph/Data/Ruby/Resubmission'
hs, b, E, M, CV, S = load_heatmaps(); beta = b[1:]; M = M[1:]
def s_ratio(B, h1, h2, m1, m2):
    f = lambda s: np.log(np.sinh(B * s * h2) / np.sinh(B * s * h1)) - np.log(m2 / m1)
    try: return brentq(f, 0.02, 3.0)
    except ValueError: return np.nan
def fresh(D, h, bt):
    d = np.load(f'{R}/Fresh_Chi{D}h{h}Beta0.0to{bt}_F32_2ndorder.npz'); return d['betas'], np.abs(d['bp_szs'])
BC = dict(zip((30, 40, 50), rocket(3, 0.2, 0.65)))
fig = plt.figure(figsize=(18, 5.6))
g = fig.add_gridspec(1, 4, width_ratios=[1.25, 0.75, 0.32, 1.05], wspace=0.08)
a0 = fig.add_subplot(g[0]); a1 = fig.add_subplot(g[1], sharey=a0); a2 = fig.add_subplot(g[3])
for B, c in BC.items():
    i = np.argmin(abs(beta - B)); x0, s0, x1, s1 = [], [], [], []
    for j in range(2, len(hs) - 2):
        if 0.05 <= hs[j] <= 0.4 and min(abs(M[i, j - 1]), abs(M[i, j + 1])) > 3e-6:
            x0.append(hs[j]); s0.append(s_ratio(B, hs[j - 1], hs[j + 1], abs(M[i, j - 1]), abs(M[i, j + 1])))
        if 2.175 <= hs[j] <= 2.325:
            y1, y2 = abs(M[i, j - 1] - 0.5), abs(M[i, j + 1] - 0.5)
            if min(y1, y2) > 3e-6: x1.append(hs[j]); s1.append(-(np.log(y2) - np.log(y1)) / (hs[j + 1] - hs[j - 1]) / B)
    a0.plot(x0, s0, '-', color=c, lw=2.2, label=r'$D = 96$, $\beta J = %d$' % B); a1.plot(x1, s1, '-', color=c, lw=2.2)
# D = 64 and D = 128 at beta J = 40 from two-field runs
pts = {64: [((0.125, 0.175), '50.0'), ((0.225, 0.275), '45.0'), ((0.3, 0.35), '60.0')], 128: [((0.125, 0.175), '50.0')]}
for D, mk in ((64, 's'), (128, 'D')):
    for (h1, h2), bt in pts[D]:
        a, c = fresh(D, h1, bt), fresh(D, h2, bt); B = 40
        a0.plot((h1 + h2) / 2, s_ratio(B, h1, h2, np.interp(B, *a), np.interp(B, *c)), mk, ms=11, color='white', mec='k', mew=1.8,
                label=(r'$D = %d$, $\beta J = 40$' % D) if (h1 == 0.125) else None)
for ax in (a0, a1):
    for y in (0.5, 4 / 7, 1.0): ax.axhline(y, color=GREY, ls='--', lw=1.5)
for y, lab, dy in ((0.5, r'$\frac{1}{2}$', -0.06), (4 / 7, r'$\frac{4}{7}$', 0.06), (1.0, r'$1$', 0.04)): a1.text(2.325, y + dy, lab, va='center', ha='right', fontsize=fs - 3)
a0.set(xlim=(0.03, 0.43), ylim=(0, 1.15), xlabel=r'$h/J$', ylabel=r'$s$'); a0.legend(loc='upper left', fontsize=fs - 6, ncol=2, columnspacing=0.8)
a0.set_title(r'Carrier Spin, $m_z = 0$'); label(a0, 'A')
a1.set(xlim=(2.16, 2.33), xlabel=r'$h/J$'); plt.setp(a1.get_yticklabels(), visible=False); a1.set_title(r'$m_z = \frac{1}{2}$ (lower side)')
def rate(y):
    m = (beta >= 40) & (beta <= 60) & (y > 3e-6)
    return -np.polyfit(beta[m], np.log(y[m]), 1)[0] if m.sum() > 10 else np.nan
sel = (hs >= 0.1) & (hs <= 0.4)
a2.plot(hs[sel], [rate(np.abs(M[:, j])) for j in np.nonzero(sel)[0]], 'o', color=BC[40], ms=9, mec='k', mew=0.8, label=r'fit, $D = 96$')
x = np.linspace(0, 0.43, 10); a2.plot(x, 0.29 - x / 2, 'k--', lw=1.8, label=r'$E_m - h/2$'); a2.plot(x, 0.43 - x, color=GREY, ls=':', lw=2.2, label=r'$\Delta_t - h$')
a2.set(xlim=(0, 0.45), ylim=(0, 0.35), xlabel=r'$h/J$', ylabel=r'$\Delta/J$'); a2.legend(loc='upper right', fontsize=fs - 4)
a2.set_title(r'Activation Gap, $m_z = 0$'); label(a2, 'B')
fig.savefig(f'{R}/carrier_spin_draft.pdf'); fig.savefig(SCR + 'carrier_spin_draft.png', dpi=60)
