from gstyle import *
from matplotlib.lines import Line2D
from scipy.signal import savgol_filter
setup()
H0, H1 = PURPLE, CORAL   # h = 0, h = 2.25J
def pair(h=1.75, wspace=0.42):
    return plt.subplots(1, 2, figsize=(COL, h), gridspec_kw=dict(wspace=wspace))

# S2: accuracy
fig, axs = pair()
ax = axs[0]
runs = {D: load_run(D, '0.0', '200.0') for D in (64, 96, 128)}
for D in (64, 96, 128):
    d = np.load(f'{ROOT}/ThermalStateResults/BPChi{D}h0.0Beta500.0.npz'); bb = d['betas']; _, s = thermo(bb, d['bp_es'], smooth=False)
    m = bb > 15; ax.plot(1 / bb[m], s[m], color=DCOL[D], lw=1.2)
    r = runs[D]; m = (r['betas'] > 15) & (r['betas'] < 196); ax.plot(1 / r['betas'][m], r['s_lc'][m], color=DCOL[D], lw=1.2, ls=(0, (3, 1.5)))
for y, c, lab, dy, va in ((S0_BETHE, PURPLE, r'$\lambda_{\rm B}/3$', -0.0003, 'top'), (S0_LC1, INK, r'$+$hexagons', 0.0002, 'bottom'), (S0_EXACT, REF, r'$\lambda/3$', 0.0003, 'bottom')):
    ax.axhline(y, color=c, ls=':', lw=0.9); ax.text(0.0022, y + dy, lab, color=c, fontsize=6, va=va)
ax.set_xscale('log'); ax.set(xlim=(2e-3, 0.05), ylim=(0.015, 0.065), xlabel=r'Temperature $T/J$')
ax.set_xticks([0.002, 0.01, 0.05]); ax.set_xticklabels([r'$0.002$', r'$0.01$', r'$0.05$']); ax.minorticks_off()
title(ax, 'A', r'Entropy density $s$, $h=0$')
ax.legend([Line2D([], [], color=GRAY, lw=1.1), Line2D([], [], color=GRAY, lw=1.1, ls=(0, (3, 1.5)))], ['BP', 'loop corr.'], loc='lower right', fontsize=6.3, handlelength=1.8)
ax = axs[1]
for h, c in [('0.0', H0), ('2.25', H1)]:
    r = load_run(128, h, '200.0'); m = (r['betas'] > 0) & (r['betas'] < 196)
    ax.plot(1 / r['betas'][m], (r['s_lc'] - r['s'])[m], color=c, label=r'$h=%s$' % ('0' if h == '0.0' else '2.25J'))
ax.axhline(0, color=GRAY, lw=0.5)
ax.legend(loc='upper right', fontsize=6.3, handlelength=1.6)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), xlabel=r'Temperature $T/J$'); title(ax, 'B', r'$s_{\rm LC} - s_{\rm BP}$, $D=128$')
hl = [Line2D([], [], color=DCOL[D], lw=1.3) for D in (64, 96, 128)]
toplegend(fig, hl, [r'$D=%d$' % D for D in (64, 96, 128)], ncol=3, y=0.97)
save(fig, 'S_accuracy_v3')

# S4: excitations
hs, b, E, M, CV, S = load_heatmaps()
fig, axs = pair()
ax = axs[0]
r = load_run(128, '0.0', '200.0'); bb = r['betas']; c = -bb**2 * np.gradient(r['e'], bb[1] - bb[0], edge_order=2)
m = (bb > 15) & (bb < 60); ax.semilogy(bb[m], c[m] / np.interp(25, bb, c), color=PURPLE)
chim = M[:, 1] / hs[1]; m2 = (b > 15) & (b < 45); ax.semilogy(b[m2], chim[m2] / np.interp(25, b, chim), color=CORAL)
x = np.linspace(25, 60, 10); ax.semilogy(x, np.exp(-0.2 * (x - 25)), color=PURPLE, ls=':', lw=1)
x = np.linspace(25, 45, 10); ax.semilogy(x, np.exp(-0.43 * (x - 25)), color=CORAL, ls=':', lw=1)
ax.set(xlim=(15, 60), ylim=(1e-7, 30), xlabel=r'$\beta J$'); ax.set_yticks([1e-6, 1e-3, 1]); title(ax, 'A', r'Decay at $h=0$')
ax = axs[1]
CHI = np.gradient(M, hs, axis=1, edge_order=2)
def gap(y, lo=40, hi=80):
    mm = (b >= lo) & (b <= hi)
    return np.nan if np.any(y[mm] <= 0) else -np.polyfit(b[mm], np.log(y[mm]), 1)[0]
sel = (hs >= 2.175) & (hs <= 2.55)
ax.axvspan(2.2, 2.525, color=GRID, lw=0)
ax.plot(hs[sel], [gap(CHI[:, j]) for j in np.nonzero(sel)[0]], 'o', color=CORAL, ms=3)
ax.set(xlim=(2.15, 2.57), ylim=(-0.01, 0.11), xlabel=r'$h/J$'); title(ax, 'B', r'$\Delta_\chi/J$, $m_z=\frac{1}{2}$')
hl = [Line2D([], [], color=PURPLE), Line2D([], [], color=CORAL), Line2D([], [], color=INK, ls=':', lw=1)]
toplegend(fig, hl, [r'$C_v$', r'$\chi_m$', r'$e^{-0.2\beta J},\ e^{-0.43\beta J}$'], ncol=3, y=0.97)
save(fig, 'S_gaps_v3')

# S5: line cuts at T = 0.005J
fig, axs = plt.subplots(3, 1, figsize=(COL, 3.0), sharex=True, gridspec_kw=dict(hspace=0.12))
i5 = -1
for k, (ax, Z, lab) in enumerate(zip(axs, [CHI, CV, S], [r'$\chi_m$', r'$C_v$', r'$s$'])):
    for h1, h2 in [(0, 0.425), (1.8, 1.875), (2.2, 2.525)]: ax.axvspan(h1, h2, color=GRID, lw=0)
    ax.plot(hs, savgol_filter(Z[i5], 5, 2) if k < 2 else Z[i5], color=PURPLE, lw=1.1)
    ax.set_ylabel(lab)
axs[2].axhline(S0_BETHE, color=REF, ls=':', lw=1); axs[2].axhline(np.log(2) / 6, color=REF, ls=':', lw=1)
axs[2].text(0.5, S0_BETHE - 0.03, r'$\lambda_{\rm B}/3$', color=REF, fontsize=7); axs[2].text(2.62, np.log(2) / 6 + 0.01, r'$\frac{1}{6}\ln 2$', color=REF, fontsize=7)
axs[0].set_ylim(0, 1.05); axs[1].set_ylim(0, 0.42); axs[2].set_ylim(0, 0.17); axs[2].set_xlim(0, 4); axs[2].set_xlabel(r'$h/J$')
axs[0].set_title(r'$T=0.005J$, $D=96$', loc='left')
save(fig, 'S_linecuts_v3')

# S3: comparison with Ref. [7]
fig, ax = plt.subplots(figsize=(COL, 1.6))
eh = np.interp(REF_HS, hs, E[-1]); de = 100 * (eh - REF_ES) / np.abs(REF_ES); ok = ~np.isnan(de)
ax.axhline(0, color=GRAY, lw=0.6)
ax.plot(REF_HS[ok], de[ok], 'o-', color=PURPLE, ms=2.5, lw=1)
ax.set(xlim=(0, 4), ylim=(-0.4, 0.1), xlabel=r'$h/J$', ylabel=r'$\%$')
ax.set_title(r'$(e_{T=0.005J} - e_{\rm CTMRG})/|e_{\rm CTMRG}|$', loc='left')
save(fig, 'S_ctmrg_v3')

# S6: six-site unit cell and BP correlation length
fig, axs = pair()
ax = axs[0]
for h, c in [('0.0', H0), ('2.25', H1)]:
    d6 = np.load(f'{ROOT}/ThermalStateResultsSymmetryBreaking/BPChi64h{h}Beta100.0.npz'); b6 = d6['betas'][1:]
    mz6 = -d6['bp_szs'][1:] / 3; e6 = d6['bp_es'][1:] - float(h) * np.abs(mz6) / 2   # six-site files: no Zeeman term, m stored as 3<Z>
    r2 = load_run(64, h, '200.0'); e2 = np.interp(b6, r2['betas'], r2['e']); mm = b6 > 0.5
    ax.plot(1 / b6[mm], np.abs(e6 - e2)[mm], color=c, lw=1)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set(xlim=(1e-2, 2), ylim=(1e-8, 1e-3), xlabel=r'Temperature $T/J$')
title(ax, 'A', r'$|e_{\rm 6\,site} - e_{\rm 2\,site}|/J$')
ax = axs[1]
for h, c in [('0.0', H0), ('2.025', GRAY), ('2.25', H1)]:
    r = load_run(96, h, '200.0', kind='CorrLength'); mm = r['betas'] > 0.5
    ax.plot(1 / r['betas'][mm], r['xi'][mm], color=c, lw=1.2)
    r = load_run(196, h, '100.0', kind='CorrLength'); mm = r['betas'] > 0.5
    ax.plot(1 / r['betas'][mm], r['xi'][mm], color=c, ls='dashed', lw=0.9)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 2), ylim=(0, 2), xlabel=r'Temperature $T/J$'); title(ax, 'B', r'BP correlation length $\xi/a$')
hl = [Line2D([], [], color=H0), Line2D([], [], color=GRAY), Line2D([], [], color=H1), Line2D([], [], color=INK, ls='dashed', lw=0.9)]
toplegend(fig, hl, [r'$h=0$', r'$h=2.025J$', r'$h=2.25J$', r'$D=196$'], ncol=4, y=0.97)
save(fig, 'S_sixsite_xi_v3')

# S7: one-third plateau
fig, axs = pair()
for D, bm in [(64, '500.0'), (96, '200.0')]:
    d = np.load(f'{ROOT}/ThermalStateResults/BPChi{D}h1.83Beta{bm}.npz'); bb = d['betas']; cv, s = thermo(bb, d['bp_es'])
    mm = bb[1:] < 220
    axs[0].plot(1 / bb[1:][mm], cv[1:][mm], color=DCOL[D], lw=1.2); axs[1].plot(1 / bb[1:][mm], s[1:][mm], color=DCOL[D], lw=1.2)
for ax in axs: ax.set_xscale('log'); ax.set_xlim(4.5e-3, 10); ax.set_xlabel(r'Temperature $T/J$'); ax.set_xticks([1e-2, 1, 10]) if False else None
axs[0].set_ylim(-0.005, 0.3); title(axs[0], 'A', r'$C_v$, $h=1.83J$')
axs[1].set_ylim(0, 0.72); title(axs[1], 'B', r'$s$, $h=1.83J$')
toplegend(fig, [Line2D([], [], color=DCOL[D]) for D in (64, 96)], [r'$D=64$', r'$D=96$'], ncol=2, y=0.97)
save(fig, 'S_onethird_v3')
