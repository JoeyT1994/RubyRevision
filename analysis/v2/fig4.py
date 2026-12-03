from jstyle import *
setup()
fig, axs = plt.subplots(2, 2, figsize=(11, 9.4), gridspec_kw=dict(hspace=0.3, wspace=0.3))
# ---- h = 2.025 ----
spec = {64: '200.0', 96: '200.0', 128: '200.0'}
cc = dcol(spec)
R = {D: load_run(D, '2.025', bm) for D, bm in spec.items()}
ax = axs[0, 0]
for D, r in R.items(): ax.plot(1 / r['betas'][1:], r['cv'][1:], color=cc[D], label=r'$D=%d$' % D)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), ylim=(-0.02, 1.15)); ax.set_ylabel(r'${\rm Heat\ Capacity}\ C_v$'); ax.set_xticklabels([])
ax.legend(loc='upper right', fontsize=fs - 3)
ax.text(0.03, 1.02, r'$h=2.025J$', transform=ax.transAxes, fontsize=fs, ha='left', va='bottom', bbox=dict(fc='whitesmoke', ec='black', lw=1.2))
ia = inset(ax, [0.36, 0.38, 0.34, 0.4])
r = R[128]; T = 1 / r['betas'][1:]; m = T < 0.05
ia.plot(T[m], r['m'][1:][m], color=cc[128], lw=2.5)
ia.set(xlim=(5e-3, 0.03)); ia.set_xticks([0.005, 0.03]); ia.set_xticklabels([r'$0.005$', r'$0.03$']); ia.set_ylabel(r'$m_z$', fontsize=fs - 4, labelpad=0); ia.set_xlabel(r'$T/J$', fontsize=fs - 4, labelpad=0)
ia.set_yticks([0.38, 0.39]); ia.set_ylim(0.374, 0.394)
label(ax, 'A', x=-0.17, y=1.02)
ax = axs[1, 0]
for D, r in R.items():
    T = 1 / r['betas'][1:]
    ax.plot(T, r['s'][1:], color=cc[D]); ax.plot(T, r['s_lc'][1:], color=cc[D], ls='dashed', lw=2.2)
ax.plot([], [], color='black', label=r'${\rm BP}$'); ax.plot([], [], color='black', ls='dashed', lw=2.2, label=r'${\rm Loop\ corrected}$')
ax.axhline(np.log(2), color=GRAY, ls='dashed', lw=2); ax.text(1.5, np.log(2) + 0.015, r'$\ln(2)$', fontsize=fs - 2)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), ylim=(0, 0.75), xlabel=r'${\rm Temperature}\ T/J$', ylabel=r'${\rm Entropy\ Density}\ s$')
ax.legend(loc='upper left', fontsize=fs - 3)
label(ax, 'B', x=-0.17, y=1.02)
# ---- h = 2.25 ----
spec = {64: '200.0', 96: '200.0', 128: '200.0', 144: '100.0'}
cc = dcol(spec)
R = {D: load_run(D, '2.25', bm) for D, bm in spec.items()}
ax = axs[0, 1]
for D, r in R.items(): ax.plot(1 / r['betas'][1:], r['cv'][1:], color=cc[D], label=r'$D=%d$' % D)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), ylim=(-0.003, 0.215)); ax.set_xticklabels([])
ax.legend(loc='upper right', fontsize=fs - 6, handlelength=1.3, labelspacing=0.25)
ax.text(0.03, 1.02, r'$h=2.25J$', transform=ax.transAxes, fontsize=fs, ha='left', va='bottom', bbox=dict(fc='whitesmoke', ec='black', lw=1.2))
zoombox(ax, 0.0125, 0.025, 0.0, 0.05)
ia = inset(ax, [0.1, 0.56, 0.36, 0.32])
r = R[128]; bb = r['betas']; c = -bb**2 * np.gradient(r['e'], bb[1] - bb[0], edge_order=2); m = (bb >= 40) & (bb <= 70)
ia.semilogy(bb[m], c[m] / bb[m]**2, color=cc[128])
p = np.polyfit(bb[m], np.log(c[m] / bb[m]**2), 1)
ia.semilogy(bb[m], np.exp(np.polyval(p, bb[m])), color='black', ls='dashed', lw=1.5, label=r'$\Delta = %.2f J$' % -p[0])
ia.set_xlim(40, 70); ia.set_xticks([40, 70]); ia.set_xlabel(r'$\beta J$', fontsize=fs - 4, labelpad=-8); ia.set_yticks([]); ia.set_yticks([], minor=True); ia.set_title(r'$C_v/\beta^2$', fontsize=fs - 4, pad=3)
ia.legend(fontsize=fs - 6, loc='lower left', framealpha=0)
label(ax, 'C', x=-0.15, y=1.02)
ax = axs[1, 1]
for D, r in R.items():
    T = 1 / r['betas'][1:]
    ax.plot(T, r['s'][1:], color=cc[D]); ax.plot(T, r['s_lc'][1:], color=cc[D], ls='dashed', lw=2.2)
ax.axhline(np.log(2), color=GRAY, ls='dashed', lw=2); ax.text(1.5, np.log(2) + 0.015, r'$\ln(2)$', fontsize=fs - 2)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), ylim=(0, 0.75), xlabel=r'${\rm Temperature}\ T/J$')
zoombox(ax, 0.005, 0.04, 0.1, 0.15)
ia = inset(ax, [0.56, 0.1, 0.41, 0.3])
for D, r in R.items():
    T = 1 / r['betas'][1:]; m = T < 0.05
    ia.plot(T[m], r['s'][1:][m], color=cc[D], lw=2.5); ia.plot(T[m], r['s_lc'][1:][m], color=cc[D], ls='dashed', lw=2)
ia.axhline(np.log(2) / 6, color=GRAY, ls='dotted', lw=2); ia.text(0.028, np.log(2) / 6 - 0.008, r'$\frac{1}{6}\ln 2$', fontsize=fs - 4)
ia.set(xlim=(5e-3, 0.04), ylim=(0.1, 0.15)); ia.set_xticks([0.01, 0.03]); ia.set_xticklabels([r'$0.01$', r'$0.03$']); ia.set_yticks([0.1, 0.15])
label(ax, 'D', x=-0.15, y=1.02)
save(fig, 'Fig4_v2')
