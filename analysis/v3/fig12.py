from gstyle import *
from matplotlib.lines import Line2D
from scipy.signal import savgol_filter
setup()
def at(r, key, T):   # nearest beta at which the quantity is available (D = 196 LC starts at beta = 100.2)
    ok = np.isfinite(r[key]); return r[key][ok][np.argmin(abs(r['betas'][ok] - 1 / T))]
runs = {64: load_run(64, '0.0', '200.0'), 96: load_run(96, '0.0', '200.0'), 128: load_run(128, '0.0', '200.0'), 144: load_run(144, '0.0', '100.0')}

# Fig. 1C is made by fig1cd.py

# ---------- Fig. 2: liquid formation and low-temperature plateau at h = 0 ----------
fig, axs = plt.subplots(1, 2, figsize=(COL, 1.75), gridspec_kw=dict(wspace=0.42))
ax = axs[0]
cruns = {16: ('100.0', 'ComputedLogZ'), 64: ('200.0', 'V2'), 96: ('200.0', 'V2'), 196: ('100.0', 'CorrLength')}
for D, (bm, kind) in cruns.items():
    rr = load_run(D, '0.0', bm, kind=kind); T = 1 / rr['betas'][1:]
    ax.plot(T, rr['cv'][1:], color=DCOL[D], lw=1.2)
ax.set_xscale('log'); ax.set(xlim=(1e-2, 30), ylim=(-0.01, 0.62), xlabel=r'Temperature $T/J$')
title(ax, 'A', r'Heat capacity $C_v$')
ax = axs[1]
r = runs[128]; T = 1 / r['betas'][1:]
ax.plot(T, r['e'][1:], color=DCOL[128], lw=1.2); ax.plot(T, r['e_lc'][1:], color=INK, lw=0.9, ls=(0, (3, 1.5)))
TT = np.logspace(0, 1, 40); B = 1 / TT
ax.plot(TT, -9/16 * B + 3/16 * B**2 + 27/256 * B**3, color=REF, ls=':', lw=1.2)
ax.set_xscale('log'); ax.set(xlim=(1e-2, 30), ylim=(-0.52, 0.0), xlabel=r'Temperature $T/J$')
title(ax, 'B', r'Energy density $e/J$')
ax.legend([Line2D([], [], color=DCOL[128], lw=1.2), Line2D([], [], color=INK, lw=0.9, ls=(0, (3, 1.5))), Line2D([], [], color=REF, ls=':', lw=1.2)],
          [r'BP, $D=128$', 'loop corr.', 'HTSE'], loc='upper left', fontsize=6, handlelength=1.6, labelspacing=0.25)
hs = [Line2D([], [], color=DCOL[D], lw=1.4) for D in (16, 64, 96, 128, 196)]
toplegend(fig, hs, [r'$D=%d$' % D for D in (16, 64, 96, 128, 196)], ncol=5, y=0.98)
save(fig, 'Fig2_v3')
