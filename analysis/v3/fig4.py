from gstyle import *
from matplotlib.lines import Line2D
setup()
fig, axs = plt.subplots(2, 2, figsize=(COL, 3.0), gridspec_kw=dict(hspace=0.62, wspace=0.42))
spec = {64: '200.0', 96: '200.0', 128: '200.0', 144: '100.0'}
R = {D: load_run(D, '2.25', bm) for D, bm in spec.items()}
ax = axs[0, 0]
for D, r in R.items(): ax.plot(1 / r['betas'][1:], r['cv'][1:], color=DCOL[D], lw=1.2)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), ylim=(-0.003, 0.17), xlabel=r'Temperature $T/J$')
title(ax, 'A', r'$C_v$, $h=2.25J$'); ax.set_xticks([1e-2, 1e-1, 1, 10])
ax = axs[0, 1]
for D, r in R.items(): ax.plot(1 / r['betas'][1:], r['s'][1:], color=DCOL[D], lw=1.2)
r = R[128]; ax.plot(1 / r['betas'][1:], r['s_lc'][1:], color=INK, ls='dashed', lw=0.9)
ax.axhline(np.log(2) / 6, color=REF, ls=':', lw=1.0); ax.text(0.025, np.log(2) / 6 - 0.011, r'$\frac{1}{6}\ln 2$', color=REF, fontsize=7)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 0.1), ylim=(0.1, 0.2), xlabel=r'Temperature $T/J$')
title(ax, 'B', r'$s$, $h=2.25J$')
spec = {64: '200.0', 96: '200.0', 128: '200.0'}
R = {D: load_run(D, '2.025', bm) for D, bm in spec.items()}
ax = axs[1, 0]
for D, r in R.items(): ax.plot(1 / r['betas'][1:], r['cv'][1:], color=DCOL[D], lw=1.2)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 0.1), ylim=(-0.02, 1.15), xlabel=r'Temperature $T/J$')
title(ax, 'C', r'$C_v$, $h=2.025J$')
ax = axs[1, 1]
for D, r in R.items(): ax.plot(1 / r['betas'][1:], r['m'][1:], color=DCOL[D], lw=1.2)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 0.1), ylim=(0.372, 0.396), xlabel=r'Temperature $T/J$')
title(ax, 'D', r'$m_z$, $h=2.025J$')
hs = [Line2D([], [], color=DCOL[D], lw=1.4) for D in (64, 96, 128, 144)] + [Line2D([], [], color=INK, ls='dashed', lw=0.9)]
toplegend(fig, hs, [r'$D=64$', r'$96$', r'$128$', r'$144$', r'Loop corr.'], ncol=5, y=0.97)
save(fig, 'Fig4_v3')
