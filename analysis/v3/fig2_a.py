"""Fig. 2 (h = 0): A heat capacity versus D with the low temperature gap fit, B energy density (BP, loop corrected, HTSE)."""
from astyle import *

fig, axs = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw=dict(wspace=0.28))
# ---------- A. heat capacity ----------
ax = axs[0]
cruns = {16: ('100.0', 'ComputedLogZ'), 64: ('200.0', 'V2'), 96: ('200.0', 'V2'), 196: ('100.0', 'CorrLength')}
cols = dict(zip(cruns, rocket(4, 0.05, 0.7)))
for D, (bm, kind) in cruns.items():
    r = load_run(D, '0.0', bm, kind=kind); T = 1 / r['betas'][1:]
    ax.plot(T, r['cv'][1:], color=cols[D], label=r'$D = %d$' % D)
ax.set_xscale('log'); ax.set(xlim=(1e-2, 50), ylim=(-0.01, 0.65), xlabel=r'Temperature $T/J$', ylabel=r'$C_v$')
ax.set_title('Heat Capacity'); label(ax, 'A')
ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.29), fontsize=fs - 5, handlelength=1.4, labelspacing=0.3)
zoombox(ax, 0.025, 0.05, -0.005, 0.27)
# inset: activated decay C_v ~ beta^2 exp(-beta Delta)
r = load_run(196, '0.0', '100.0', kind='CorrLength'); b = r['betas']; m = (b > 20) & (b < 40)
p = np.polyfit(b[m], np.log(r['cv'][m] / b[m] ** 2), 1); gap = -p[0]
ia = inset(ax, [0.5, 0.63, 0.46, 0.32])
ia.semilogy(b[m], r['cv'][m] / b[m] ** 2, color=cols[196], lw=2.5)
ia.semilogy(b[m], np.exp(np.polyval(p, b[m])), 'k--', lw=1.5, label=r'$\Delta = %.2fJ$' % gap)
ia.set_xlabel(r'$\beta J$', fontsize=fs - 3, labelpad=0); ia.set_ylabel(r'$C_v/\beta^2$', fontsize=fs - 3, labelpad=0)
ia.set_xlim(19, 41); ia.set_xticks([20, 40]); ia.legend(fontsize=fs - 5, loc='upper right', frameon=False, handlelength=1.2)
# ---------- B. energy density ----------
ax = axs[1]
r = load_run(128, '0.0', '200.0'); T = 1 / r['betas'][1:]
ax.plot(T, r['e'][1:], color=CRIMSON, label=r'BP, $D = 128$')
ax.plot(T, r['e_lc'][1:], color='k', ls=':', label='Loop corrected')
TT = np.logspace(0, 1.7, 60); B = 1 / TT
ax.plot(TT, -9/16 * B + 3/16 * B**2 + 27/256 * B**3, color=HTSE, lw=2.5, label=r'$3^{\rm rd}$ order HTSE')
ax.set_xscale('log'); ax.set(xlim=(1e-2, 50), ylim=(-0.52, 0.02), xlabel=r'Temperature $T/J$', ylabel=r'$e/J$')
ax.set_title('Energy Density'); label(ax, 'B')
ax.legend(loc='upper left')
save(fig, 'Fig2_v3')
print('gap fit (D=196, beta 20-40):', gap)
