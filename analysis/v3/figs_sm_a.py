"""Supplemental figures in the style of Plot_Antonio.py."""
from astyle import *
from scipy.signal import savgol_filter

H0, H1 = plt.get_cmap('rocket')(0.3), plt.get_cmap('rocket')(0.65)
DC = dict(zip((64, 96, 128, 144, 196), rocket(5, 0.1, 0.8)))
def pair(h=5.4):
    return plt.subplots(1, 2, figsize=(14, h), gridspec_kw=dict(wspace=0.3))
def finish(ax, letter, ttl):
    ax.set_title(ttl); label(ax, letter)

# ---------------- S2: accuracy ----------------
fig, axs = pair()
ax = axs[0]
runs = {D: load_run(D, '0.0', '200.0') for D in (64, 96, 128)}
for D in (64, 96, 128):
    d = np.load(f'{ROOT}/ThermalStateResults/BPChi{D}h0.0Beta500.0.npz'); bb = d['betas']; _, s = thermo(bb, d['bp_es'], smooth=False)
    m = bb > 15; ax.plot(1 / bb[m], s[m], color=DC[D], label=r'$D = %d$' % D)
    r = runs[D]; m = (r['betas'] > 15) & (r['betas'] < 196); ax.plot(1 / r['betas'][m], r['s_lc'][m], color=DC[D], ls='--', lw=2.5)
for y, c, ls, lab, va, dy in ((S0_EXACT, GREY, '--', r'$\lambda/3$', 'bottom', 0.0004), (S0_LC1, 'k', ':', r'$\lambda_{\rm B}/3 + W_6$', 'bottom', 0.0004), (S0_BETHE, CRIMSON, ':', r'$\lambda_{\rm B}/3$', 'top', -0.0004)):
    ax.axhline(y, color=c, ls=ls, lw=2); ax.text(0.00215, y + dy, lab, color=c, fontsize=fs - 4, va=va)
ax.set_xscale('log'); ax.set(xlim=(2e-3, 0.05), ylim=(0.015, 0.065), xlabel=r'Temperature $T/J$', ylabel=r'$s$')
ax.set_xticks([0.002, 0.01, 0.05]); ax.set_xticklabels([r'$0.002$', r'$0.01$', r'$0.05$']); ax.minorticks_off()
from matplotlib.lines import Line2D
l1 = ax.legend(loc='lower right', fontsize=fs - 5)
ax.add_artist(l1); ax.legend([Line2D([], [], color='gray'), Line2D([], [], color='gray', ls='--', lw=2.5)], ['BP', 'Loop corr.'], loc='lower center', fontsize=fs - 5)
finish(ax, 'A', r'Entropy Density, $h = 0$')
ax = axs[1]
for h, c in [('0.0', H0), ('2.25', H1)]:
    r = load_run(128, h, '200.0'); m = (r['betas'] > 0) & (r['betas'] < 196)
    ax.plot(1 / r['betas'][m], (r['s_lc'] - r['s'])[m], color=c, label=r'$h = %s$' % ('0' if h == '0.0' else '2.25J'))
ax.axhline(0, color=GREY, lw=1.5)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), xlabel=r'Temperature $T/J$', ylabel=r'$s_{\rm LC} - s_{\rm BP}$'); ax.legend(loc='upper right', fontsize=fs - 4)
finish(ax, 'B', r'Loop Correction, $D = 128$')
save(fig, 'S_accuracy_v3')

# ---------------- heat-map data ----------------
hs, b, E, M, CV, S = load_heatmaps(); CHI = np.gradient(M, hs, axis=1, edge_order=2)
PL = [(0, 0.425), (1.8, 1.875), (2.2, 2.525)]

# ---------------- S3: comparison with Ref. [7] ----------------
fig, axs = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw=dict(wspace=0.32, width_ratios=[1, 1.15]))
ax = axs[0]
r = load_run(128, '0.0', '200.0'); TT0 = 1 / r['betas'][1:]
ax.plot(TT0, r['e'][1:], color=CRIMSON, label=r'BP, $D = 128$')
ax.plot(TT0, r['e_lc'][1:], color='k', ls=':', label='Loop corrected')
TT = np.logspace(0, 1.7, 60); B = 1 / TT
ax.plot(TT, -9/16 * B + 3/16 * B**2 + 27/256 * B**3, color=HTSE, lw=2.5, label=r'$3^{\rm rd}$ order HTSE')
ax.axhline(REF_ES[0], color=GREY, ls='--', lw=1.8, label=r'Ref.~[7], $T = 0$')
ax.set_xscale('log'); ax.set(xlim=(5e-3, 50), ylim=(-0.52, 0.02), xlabel=r'Temperature $T/J$', ylabel=r'$e/J$')
ax.legend(loc='upper left', fontsize=fs - 5)
ia = inset(ax, [0.1, 0.27, 0.4, 0.32])
ia.plot(TT0, r['e'][1:], color=CRIMSON, lw=2.2); ia.plot(TT0, r['e_lc'][1:], color='k', ls=':', lw=2.2); ia.axhline(REF_ES[0], color=GREY, ls='--', lw=1.6)
ia.set_xscale('log'); ia.set(xlim=(5e-3, 0.03), ylim=(-0.4992, -0.4980)); ia.set_yticks([]); ia.text(0.0055, r['e_lc'][np.argmin(abs(r['betas'] - 100))] + 0.00005, r'$%.4f$' % r['e_lc'][np.argmin(abs(r['betas'] - 100))], fontsize=fs - 7, va='bottom'); ia.text(0.0055, REF_ES[0] - 0.00005, r'$%.4f$' % REF_ES[0], fontsize=fs - 7, va='top', color='dimgray'); ia.minorticks_off(); ia.set_xticks([0.01]); ia.set_xticklabels([r'$0.01$'])
finish(ax, 'A', r'Energy Density, $h = 0$')
ax = axs[1]
eh = np.interp(REF_HS, hs, E[-1]); de = 100 * (eh - REF_ES) / np.abs(REF_ES); ok = ~np.isnan(de)
ax.axhline(0, color=GREY, lw=1.5)
ax.plot(REF_HS[ok], de[ok], 'o-', color=CRIMSON, ms=7, mec='k', mew=0.8, lw=2)
ax.set(xlim=(0, 4), ylim=(-0.4, 0.1), xlabel=r'$h/J$', ylabel=r'$100\,(e_{T=0.005J} - e_{\rm Ref.\,[7]})/|e_{\rm Ref.\,[7]}|$')
ax.yaxis.label.set_size(fs - 5); finish(ax, 'B', r'Energy Relative to Ref.~[7]')
save(fig, 'S_ctmrg_v3')

# ---------------- S4: excitations ----------------
fig, axs = pair()
ax = axs[0]
r = load_run(128, '0.0', '200.0'); bb = r['betas']; c = -bb**2 * np.gradient(r['e'], bb[1] - bb[0], edge_order=2)
m = (bb > 15) & (bb < 60); ax.semilogy(bb[m], c[m] / np.interp(25, bb, c), color=H0, label=r'$C_v$')
chim = M[:, 1] / hs[1]; m2 = (b > 15) & (b < 45); ax.semilogy(b[m2], chim[m2] / np.interp(25, b, chim), color=H1, label=r'$\chi_m$')
ax.set(xlim=(15, 60), ylim=(3e-4, 30), xlabel=r'$\beta J$', ylabel=r'normalized at $\beta J = 25$'); ax.yaxis.label.set_size(fs - 3)
ax.set_yticks([1e-3, 1e-2, 1e-1, 1]); ax.legend(loc='lower left', fontsize=fs - 3)
finish(ax, 'A', r'Decay at $h = 0$')
ax = axs[1]
def gap(y, lo=40, hi=80):
    mm = (b >= lo) & (b <= hi)
    return np.nan if np.any(y[mm] <= 0) else -np.polyfit(b[mm], np.log(y[mm]), 1)[0]
sel = (hs >= 2.175) & (hs <= 2.55)
ax.axvspan(2.2, 2.525, color='whitesmoke', lw=0)
ax.plot(hs[sel], [gap(CHI[:, j]) for j in np.nonzero(sel)[0]], 's', color=H1, ms=9, mec='k', mew=1)
ax.set(xlim=(2.15, 2.57), ylim=(-0.01, 0.11), xlabel=r'$h/J$', ylabel=r'$\Delta_\chi/J$')
finish(ax, 'B', r'Gap of $\chi_m$, $m_z = \frac{1}{2}$')
save(fig, 'S_gaps_v3')

# ---------------- S5: line cuts at T = 0.005J ----------------
fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True, gridspec_kw=dict(hspace=0.1))
for k, (ax, Z, lab) in enumerate(zip(axs, [CHI, CV, S], [r'$\chi_m$', r'$C_v$', r'$s$'])):
    for h1, h2 in PL: ax.axvspan(h1, h2, color='whitesmoke', lw=0)
    ax.plot(hs, savgol_filter(Z[-1], 5, 2) if k < 2 else Z[-1], color=CRIMSON); ax.set_ylabel(lab)
for y, lab, dy in ((S0_BETHE, r'$\lambda_{\rm B}/3$', -0.02), (np.log(2) / 6, r'$\frac{1}{6}\ln 2$', 0.006)):
    axs[2].axhline(y, color=GREY, ls='--', lw=1.8); axs[2].text(0.55 if dy < 0 else 2.62, y + dy, lab, fontsize=fs - 3)
axs[0].set_ylim(0, 1.05); axs[1].set_ylim(0, 0.42); axs[2].set_ylim(0, 0.17); axs[2].set_xlim(0, 4); axs[2].set_xlabel(r'$h/J$')
axs[0].set_title(r'$T = 0.005J$, $D = 96$')
save(fig, 'S_linecuts_v3')

# ---------------- S6: six-site cell and BP correlation length ----------------
fig, axs = pair()
ax = axs[0]
for h, c in [('0.0', H0), ('2.25', H1)]:
    d6 = np.load(f'{ROOT}/ThermalStateResultsSymmetryBreaking/BPChi64h{h}Beta100.0.npz'); b6 = d6['betas'][1:]
    mz6 = -d6['bp_szs'][1:] / 3; e6 = d6['bp_es'][1:] - float(h) * np.abs(mz6) / 2   # six-site files: no Zeeman term, m stored as 3<Z>
    r2 = load_run(64, h, '200.0'); e2 = np.interp(b6, r2['betas'], r2['e']); mm = b6 > 0.5
    ax.plot(1 / b6[mm], np.abs(e6 - e2)[mm], color=c, lw=2, label=r'$h = %s$' % ('0' if h == '0.0' else '2.25J'))
ax.set_xscale('log'); ax.set_yscale('log'); ax.set(xlim=(1e-2, 2), ylim=(1e-8, 1e-3), xlabel=r'Temperature $T/J$', ylabel=r'$|e_{\rm 6\,site} - e_{\rm 2\,site}|/J$')
ax.legend(loc='upper left', fontsize=fs - 4); finish(ax, 'A', r'Six-Site Cell, $D = 64$')
ax = axs[1]
for h, c in [('0.0', H0), ('2.025', GREY), ('2.25', H1)]:
    r = load_run(96, h, '200.0', kind='CorrLength'); mm = r['betas'] > 0.5
    ax.plot(1 / r['betas'][mm], r['xi'][mm], color=c, label=r'$h = %s$' % ('0' if h == '0.0' else h + 'J'))
    r = load_run(196, h, '100.0', kind='CorrLength'); mm = r['betas'] > 0.5
    ax.plot(1 / r['betas'][mm], r['xi'][mm], color=c, ls='--', lw=2.2)
ax.plot([], [], color='k', ls='--', lw=2.2, label=r'$D = 196$')
ax.set_xscale('log'); ax.set(xlim=(5e-3, 2), ylim=(0, 2), xlabel=r'Temperature $T/J$', ylabel=r'$\xi/a$')
ax.legend(loc='lower left', fontsize=fs - 5, ncol=2, columnspacing=0.8); finish(ax, 'B', 'BP Correlation Length')
save(fig, 'S_sixsite_xi_v3')

# ---------------- S7: columnar pinning field ----------------
D6 = '/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/six_site'; EPS = [0.005, 0.01, 0.02]
EC = dict(zip(EPS, rocket(3, 0.25, 0.7)))
def Oc(chi, eps):
    d = np.load(f'{D6}/SixSiteChi{chi}h0.0eps{eps}scan.npz'); bb = d['betas']; bo = d['bond_es'].reshape(len(bb), 9)
    p = np.array([3, 5, 7]) - 1; o = np.setdiff1d(np.arange(9), p); return bb, bo[:, p].mean(1) - bo[:, o].mean(1)
def Opin(chi, eps):
    bb, o = Oc(chi, eps); b0, o0 = Oc(chi, 0.0); return bb, o - np.interp(bb, b0, o0)
O_SAT = np.mean([Opin(chi, 0.02)[1][1 / Opin(chi, 0.02)[0] < 0.02].mean() for chi in (32, 64)]); A = abs(O_SAT)
fig, axs = pair()
for chi, ls in ((32, '--'), (64, '-')):
    for eps in EPS:
        bb, o = Opin(chi, eps); T6 = 1 / bb
        axs[0].plot(T6, -o / eps, color=EC[eps], ls=ls, lw=2.5, label=r'$\epsilon = %g$' % eps if chi == 64 else None)
        m = T6 < 0.05; axs[1].plot(A * eps / T6[m], o[m] / O_SAT, color=EC[eps], ls=ls, lw=2.5)
Tc = np.geomspace(5e-3, 0.06, 50); axs[0].plot(Tc, A * A / Tc, color='k', ls=':', lw=2, label=r'$a^2/T$')
axs[0].set_xscale('log'); axs[0].set_yscale('log'); axs[0].set(xlim=(5e-3, 0.5), ylim=(1, 400), xlabel=r'Temperature $T/J$', ylabel=r'$-\chi_O = -O/\epsilon$')
axs[0].legend(loc='lower left', fontsize=fs - 5); finish(axs[0], 'A', 'Pinned Susceptibility')
x = np.linspace(0, 1.6, 300); w = np.exp(x); n = np.where(w >= 2, 1.0, w / (w + 8 * np.clip(1 - w / 2, 0, None) ** 2))
axs[1].plot(x, (3 * n - 1) / 2, color='k', ls=':', lw=2, label='free dimers')
axs[1].plot([], [], color='gray', ls='--', lw=2.5, label=r'$D = 32$'); axs[1].plot([], [], color='gray', lw=2.5, label=r'$D = 64$')
axs[1].set(xlim=(0, 1.6), ylim=(0, 1.05), xlabel=r'$a\epsilon/T$', ylabel=r'$O/O_{\rm sat}$'); axs[1].legend(loc='lower right', fontsize=fs - 5)
finish(axs[1], 'B', r'Collapse, $T < 0.05J$')
save(fig, 'S_sixsite_pin')

# ---------------- S8: h = 2.25J and 2.025J ----------------
fig, axs = plt.subplots(2, 2, figsize=(14, 10.5), gridspec_kw=dict(hspace=0.45, wspace=0.3))
R = {D: load_run(D, '2.25', bm) for D, bm in {64: '200.0', 96: '200.0', 128: '200.0', 144: '100.0'}.items()}
for D, r in R.items():
    axs[0, 0].plot(1 / r['betas'][1:], r['cv'][1:], color=DC[D], label=r'$D = %d$' % D)
    axs[0, 1].plot(1 / r['betas'][1:], r['s'][1:], color=DC[D])
r = R[128]; axs[0, 1].plot(1 / r['betas'][1:], r['s_lc'][1:], color='k', ls=':', label=r'Loop corr., $D = 128$')
axs[0, 1].axhline(np.log(2) / 6, color=GREY, ls='--', lw=1.8); axs[0, 1].text(0.0055, np.log(2) / 6 - 0.003, r'$\frac{1}{6}\ln 2$', fontsize=fs - 2, va='top')
axs[0, 0].set_xscale('log'); axs[0, 0].set(xlim=(5e-3, 10), ylim=(-0.003, 0.17), xlabel=r'Temperature $T/J$', ylabel=r'$C_v$'); axs[0, 0].legend(loc='upper left', fontsize=fs - 5)
finish(axs[0, 0], 'A', r'Heat Capacity, $h = 2.25J$')
axs[0, 1].set_xscale('log'); axs[0, 1].set(xlim=(5e-3, 0.1), ylim=(0.1, 0.2), xlabel=r'Temperature $T/J$', ylabel=r'$s$'); axs[0, 1].legend(loc='upper left', fontsize=fs - 5)
finish(axs[0, 1], 'B', r'Entropy, $h = 2.25J$')
R = {D: load_run(D, '2.025', '200.0') for D in (64, 96, 128)}
for D, r in R.items():
    axs[1, 0].plot(1 / r['betas'][1:], r['cv'][1:], color=DC[D], label=r'$D = %d$' % D); axs[1, 1].plot(1 / r['betas'][1:], r['m'][1:], color=DC[D])
axs[1, 0].set_xscale('log'); axs[1, 0].set(xlim=(5e-3, 0.1), ylim=(-0.02, 1.15), xlabel=r'Temperature $T/J$', ylabel=r'$C_v$'); axs[1, 0].legend(loc='upper right', fontsize=fs - 5)
finish(axs[1, 0], 'C', r'Heat Capacity, $h = 2.025J$')
axs[1, 1].set_xscale('log'); axs[1, 1].set(xlim=(5e-3, 0.1), ylim=(0.372, 0.396), xlabel=r'Temperature $T/J$', ylabel=r'$m_z$')
finish(axs[1, 1], 'D', r'Magnetization, $h = 2.025J$')
save(fig, 'Fig4_v3')

# ---------------- S9: one-third plateau ----------------
fig, axs = pair()
C4 = rocket(4, 0.15, 0.75)
for (D, bm), c in zip([(32, '1000.0'), (64, '500.0'), (96, '200.0')], C4):
    d = np.load(f'{ROOT}/ThermalStateResults/BPChi{D}h1.83Beta{bm}.npz'); bb = d['betas']; cv, s = thermo(bb, d['bp_es']); mm = (bb > 20) & (bb < 0.99 * bb[-1])
    axs[0].plot(1 / bb[mm], cv[mm], color=c, label=r'$D = %d$' % D); axs[1].plot(1 / bb[mm], s[mm], color=c)
d = np.load('/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/Fresh_Chi128h1.83Beta0.0to200.0_F32_2ndorder.npz'); bb, e = d['betas'], d['bp_es']
from scipy.integrate import cumulative_trapezoid
from scipy.signal import savgol_filter
s128 = np.log(2) + bb * e - cumulative_trapezoid(e, bb, initial=0); m5 = bb >= 10
cv128 = -bb[m5] ** 2 * np.gradient(savgol_filter(e[m5], 21, 3), bb[m5]); dl = savgol_filter(d['delta_lc'][m5] / 3, 21, 2)
slc128 = s128[m5] + dl - bb[m5] * np.gradient(dl, bb[m5]); mm = (bb[m5] > 20) & (bb[m5] < 0.99 * bb[-1])
axs[0].plot(1 / bb[m5][mm], cv128[mm], color=C4[3], label=r'$D = 128$'); axs[1].plot(1 / bb[m5][mm], s128[m5][mm], color=C4[3])
axs[1].plot(1 / bb[m5][mm], slc128[mm], color='k', ls=':', lw=2.5, label=r'Loop corrected, $D = 128$')
for ax in axs: ax.set_xscale('log'); ax.set_xlim(2e-3, 0.05); ax.set_xlabel(r'Temperature $T/J$'); ax.set_xticks([0.002, 0.01, 0.05]); ax.set_xticklabels([r'$0.002$', r'$0.01$', r'$0.05$']); ax.minorticks_off()
axs[0].set(ylim=(-0.01, 0.68), ylabel=r'$C_v$'); axs[0].legend(loc='upper right', fontsize=fs - 4); finish(axs[0], 'A', r'Heat Capacity, $h = 1.83J$')
axs[1].axhline(0, color=GREY, ls='--', lw=1.8); axs[1].set(ylim=(-0.25, 0.32), ylabel=r'$s$'); axs[1].legend(loc='upper left', fontsize=fs - 5); finish(axs[1], 'B', r'Entropy, $h = 1.83J$')
save(fig, 'S_onethird_v3')
print('done')
