from jstyle import *
import os
setup()
C0, C1 = '#a11a5b', '#e8603c'   # h = 0, h = 2.25 (rocket)
def two(figsize=(14, 5.6)):
    return plt.subplots(1, 2, figsize=figsize, gridspec_kw=dict(wspace=0.3))

# S2: accuracy
fig, axs = two()
r = load_run(128, '0.0', '200.0'); T = 1 / r['betas'][1:]
ax = axs[0]
ax.plot(T, r['e'][1:], color=C0, label=r'${\rm BP}\ D=128$'); ax.plot(T, r['e_lc'][1:], color='black', ls='dotted', label=r'${\rm Loop\ corrected}$')
TT = np.logspace(0, 1, 40); B = 1 / TT
ax.plot(TT, -9/16 * B + 3/16 * B**2 + 27/256 * B**3, color='cornflowerblue', label=r'$3^{\rm rd}\ {\rm order\ HTSE}$')
ax.axhline(REF_ES[0], color=GRAY, ls='dashed', lw=2)
ax.set_xscale('log'); ax.set(xlim=(1e-2, 10), ylim=(-0.52, 0), xlabel=r'${\rm Temperature}\ T/J$'); ax.set_title(r'${\rm Energy\ Density}\ (h=0)$', fontsize=fs + 2)
ax.legend(loc='upper left', fontsize=fs - 3); label(ax, 'A')
ax = axs[1]
for h, c, lab in [('0.0', C0, r'$h=0$'), ('2.25', C1, r'$h=2.25J$')]:
    r = load_run(128, h, '200.0'); T = 1 / r['betas'][1:]
    ax.plot(T, (r['s_lc'] - r['s'])[1:], color=c, label=lab)
ax.axhline(0, color=GRAY, lw=1.5)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), xlabel=r'${\rm Temperature}\ T/J$'); ax.set_title(r'${\rm Loop\ correction\ to}\ s$', fontsize=fs + 2)
ax.legend(loc='upper right', fontsize=fs - 3); label(ax, 'B')
save(fig, 'S_accuracy')

# S4a: singlet vs triplet decay at h = 0, magnetic gap across the 1/2 plateau
fig, axs = two()
hs, b, E, M, CV, S = load_heatmaps()
ax = axs[0]
r = load_run(128, '0.0', '200.0'); bb = r['betas']; c = -bb**2 * np.gradient(r['e'], bb[1] - bb[0], edge_order=2)
m = (bb > 15) & (bb < 60); ax.semilogy(bb[m], c[m] / np.interp(25, bb, c), color=C0, label=r'$C_v$')
chim = M[:, 1] / hs[1]; m2 = (b > 15) & (b < 45); ax.semilogy(b[m2], chim[m2] / np.interp(25, b, chim), color=C1, label=r'$\chi_m$')
x = np.linspace(25, 60, 10); ax.semilogy(x, np.exp(-0.2 * (x - 25)), color=C0, ls='dashed', lw=1.5)
x = np.linspace(25, 45, 10); ax.semilogy(x, np.exp(-0.43 * (x - 25)), color=C1, ls='dashed', lw=1.5)
ax.text(51, 1.5e-4, r'$e^{-0.2\beta J}$', fontsize=fs - 2, color=C0); ax.text(40.5, 3e-5, r'$e^{-0.43\beta J}$', fontsize=fs - 2, color=C1)
ax.set(xlim=(15, 60), ylim=(1e-7, 30), xlabel=r'$\beta J$'); ax.set_title(r'${\rm Normalized\ decay}\ (h=0)$', fontsize=fs + 2)
ax.legend(loc='upper right', fontsize=fs - 3); label(ax, 'A')
ax = axs[1]
CHI = np.gradient(M, hs, axis=1, edge_order=2)
def gap(y, lo=40, hi=80):
    mm = (b >= lo) & (b <= hi)
    return np.nan if np.any(y[mm] <= 0) else -np.polyfit(b[mm], np.log(y[mm]), 1)[0]
sel = (hs >= 2.175) & (hs <= 2.55)
ax.plot(hs[sel], [gap(CHI[:, j]) for j in np.nonzero(sel)[0]], 'o', color=C1, ms=10)
ax.axvspan(2.2, 2.525, color='lightgray', alpha=0.35, lw=0)
ax.set(xlim=(2.15, 2.57), ylim=(-0.01, 0.11), xlabel=r'$h/J$', ylabel=r'$\Delta_\chi/J$'); ax.set_title(r'${\rm Magnetic\ gap},\ m_z=\frac{1}{2}$', fontsize=fs + 2)
label(ax, 'B')
save(fig, 'S_gaps')

# S: line cuts at T = 0.005J
fig, axs = plt.subplots(3, 1, figsize=(9, 10), sharex=True, gridspec_kw=dict(hspace=0.08))
i5 = -1; CVr, Sr, CHIr = CV[1:], S[1:], CHI[1:]
from scipy.signal import savgol_filter
for ax, Z, lab in zip(axs, [CHIr, CVr, Sr], [r'$\chi_m$', r'$C_v$', r'$s$']):
    for h1, h2 in [(0, 0.425), (1.8, 1.875), (2.2, 2.525)]: ax.axvspan(h1, h2, color='lightgray', alpha=0.4, lw=0)
    ax.plot(hs, savgol_filter(Z[i5], 5, 2) if lab != r'$s$' else Z[i5], color='black')
    ax.set_ylabel(lab)
axs[2].axhline(S0_BETHE, color=C0, ls='dashed', lw=2); axs[2].axhline(np.log(2) / 6, color=C1, ls='dashed', lw=2)
axs[2].text(0.6, S0_BETHE - 0.03, r'$\lambda_{\rm B}/3$', color=C0, fontsize=fs - 2); axs[2].text(2.6, np.log(2) / 6 + 0.012, r'$\frac{1}{6}\ln 2$', color=C1, fontsize=fs - 2)
axs[0].set_ylim(0, 1.05); axs[1].set_ylim(0, 0.42); axs[2].set_ylim(0, 0.17); axs[2].set_xlim(0, 4); axs[2].set_xlabel(r'$h/J$')
axs[0].set_title(r'$T = 0.005J,\ D=96$', fontsize=fs + 2)
save(fig, 'S_linecuts')

# S: comparison with Ref. [7]
fig, axs = two()
ax = axs[0]
eh = np.interp(REF_HS, hs, E[-1]); de = 100 * (eh - REF_ES) / np.abs(REF_ES); ok = ~np.isnan(de)
ax.axhline(0, color=GRAY, ls='dashed', lw=2)
ax.plot(REF_HS[ok], de[ok], 'o-', color=C0, ms=6, lw=2)
ax.set(xlim=(0, 4), ylim=(-0.4, 0.1), xlabel=r'$h/J$'); ax.set_title(r'$(e_{T=0.005J}-e_{\rm CTMRG})/|e_{\rm CTMRG}|\ (\%)$', fontsize=fs)
label(ax, 'A')
ax = axs[1]
for h, c in [('0.0', C0), ('2.25', C1)]:
    for D, ls in [(96, 'solid'), (128, 'dashed')]:
        r = load_run(D, h, '200.0'); T = 1 / r['betas'][1:]
        ref = REF_ES[np.argmin(abs(REF_HS - float(h)))]
        ax.plot(T, 1e4 * (r['e_lc'][1:] - ref), color=c, ls=ls, lw=2.5)
ax.axhline(0, color=GRAY, ls='dashed', lw=2)
ax.plot([], [], color=C0, label=r'$h=0$'); ax.plot([], [], color=C1, label=r'$h=2.25J$')
ax.plot([], [], color='black', label=r'$D=96$'); ax.plot([], [], color='black', ls='dashed', label=r'$D=128$')
ax.set(xlim=(5e-3, 0.05), ylim=(-9, 12), xlabel=r'${\rm Temperature}\ T/J$'); ax.set_xticks([0.01, 0.02, 0.03, 0.04, 0.05]); ax.set_title(r'$(e - e_{\rm CTMRG})\times 10^4/J$', fontsize=fs)
ax.legend(loc='upper left', fontsize=fs - 4, ncol=2); label(ax, 'B')
save(fig, 'S_ctmrg')

# S: six-site vs two-site, BP correlation length
fig, axs = two()
ax = axs[0]
for h, c, lab in [('0.0', C0, r'$h=0$'), ('2.25', C1, r'$h=2.25J$')]:
    d6 = np.load(f'{ROOT}/ThermalStateResultsSymmetryBreaking/BPChi64h{h}Beta100.0.npz'); b6 = d6['betas'][1:]
    mz6 = -d6['bp_szs'][1:] / 3; e6 = d6['bp_es'][1:] - float(h) * np.abs(mz6) / 2   # six-site files: no Zeeman term, m stored as 3<Z>
    r2 = load_run(64, h, '200.0'); e2 = np.interp(b6, r2['betas'], r2['e']); mm = b6 > 0.5
    ax.plot(1 / b6[mm], np.abs(e6 - e2)[mm], color=c, label=lab)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set(xlim=(1e-2, 2), ylim=(1e-8, 1e-3), xlabel=r'${\rm Temperature}\ T/J$')
ax.set_title(r'$|e_{\rm 6\,site} - e_{\rm 2\,site}|/J,\ D=64$', fontsize=fs); ax.legend(loc='upper right', fontsize=fs - 3); label(ax, 'A')
ax = axs[1]
for h, c, lab in [('0.0', C0, r'$h=0$'), ('2.025', 'black', r'$h=2.025J$'), ('2.25', C1, r'$h=2.25J$')]:
    r = load_run(96, h, '200.0', kind='CorrLength'); mm = r['betas'] > 0.5
    ax.plot(1 / r['betas'][mm], r['xi'][mm], color=c, label=lab)
    r = load_run(196, h, '100.0', kind='CorrLength'); mm = r['betas'] > 0.5
    ax.plot(1 / r['betas'][mm], r['xi'][mm], color=c, ls='dotted', lw=2.5)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 2), ylim=(0, 2), xlabel=r'${\rm Temperature}\ T/J$'); ax.set_title(r'${\rm BP\ correlation\ length}\ \xi/a$', fontsize=fs)
ax.legend(loc='upper right', fontsize=fs - 3); label(ax, 'B')
save(fig, 'S_sixsite_xi')

# S: one-third plateau (as original onethird_gap figure)
fig, axs = two()
cc = dcol([64, 96]); 
for D, bm in [(64, '500.0'), (96, '200.0')]:
    d = np.load(f'{ROOT}/ThermalStateResults/BPChi{D}h1.83Beta{bm}.npz'); bb = d['betas']; cv, s = thermo(bb, d['bp_es'])
    mm = bb[1:] < 220
    axs[0].plot(1 / bb[1:][mm], cv[1:][mm], color=cc[D], label=r'$D=%d$' % D); axs[1].plot(1 / bb[1:][mm], s[1:][mm], color=cc[D], label=r'$D=%d$' % D)
for ax in axs: ax.set_xscale('log'); ax.set_xlim(4e-3, 10); ax.set_xlabel(r'${\rm Temperature}\ T/J$')
axs[0].set_ylim(-0.005, 0.3); axs[0].set_title(r'${\rm Heat\ Capacity}\ (h=1.83J)$', fontsize=fs + 2); axs[0].legend(loc='upper right', fontsize=fs - 3)
axs[1].set_ylim(0, 0.75); axs[1].set_title(r'${\rm Entropy\ Density}\ (h=1.83J)$', fontsize=fs + 2)
axs[1].axhline(np.log(2), color=GRAY, ls='dashed', lw=2)
label(axs[0], 'A'); label(axs[1], 'B')
save(fig, 'S_onethird')
