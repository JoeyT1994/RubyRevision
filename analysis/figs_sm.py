from style import *; from ruby_data import *; from features import *
import numpy as np, matplotlib.pyplot as plt, re, ast
setup()
SCR = '/tmp/claude-2043/-mnt-home-jtindall-Documents-Ruby/d851243a-3588-4a97-9d36-1fc35050bc84/scratchpad/'

# ---------- S1: accuracy: HTSE, loop-correction size, bond-dimension convergence ----------
fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.05), gridspec_kw=dict(wspace=0.42))
ax = axs[0]
r = load_run(128, '0.0', '200.0'); T = 1 / r['betas'][1:]; bb = r['betas'][1:]
ax.plot(T, r['e'][1:], color=BLUE, lw=1.1, label=r'BP, $D=128$')
ax.plot(T, r['e_lc'][1:], color=INK, lw=0.8, ls=(0, (2, 1.4)), label='loop corr.')
TT = np.logspace(0, 1.5, 50); B = 1 / TT
ax.plot(TT, -9/16 * B + 3/16 * B**2 + 27/256 * B**3, color=ORANGE, lw=1.0, ls='--', label=r'HTSE $\mathcal{O}(\beta^3)$')
ax.axhline(REF_ES[0], color=MUTED, lw=0.6, ls=':')
ax.set_xscale('log'); ax.set(xlim=(5e-3, 30), ylim=(-0.52, 0.0), xlabel=r'$T/J$', ylabel=r'$e/J$'); ax.legend(loc='upper left', fontsize=6)
panel_label(ax, 'a', x=-0.2)
ax = axs[1]
for h, c, mk in [('0.0', BLUE, '-'), ('2.25', AQUA, '-')]:
    r = load_run(128, h, '200.0'); T = 1 / r['betas'][1:]
    ax.plot(T, np.abs(r['e_lc'] - r['e_bpz'])[1:], color=c, lw=1.0, label=r'$|\delta e|$, $h=%s$' % h.rstrip('0').rstrip('.') if h != '0.0' else r'$|\delta e|$, $h=0$')
    ax.plot(T, np.abs(r['s_lc'] - r['s'])[1:], color=c, lw=1.0, ls=(0, (2.5, 1.2)), label=r'$|\delta s|$')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set(xlim=(5e-3, 10), ylim=(1e-7, 1), xlabel=r'$T/J$', ylabel='loop correction')
ax.legend(loc='upper right', fontsize=5.6, ncol=2, columnspacing=0.6, handlelength=1.3)
panel_label(ax, 'b', x=-0.22)
ax = axs[2]
for h, c, ref in [('0.0', BLUE, REF_ES[0]), ('2.25', AQUA, REF_ES[np.argmin(abs(REF_HS - 2.25))])]:
    Ds, es = [], []
    for D, bm in [(32, '200.0'), (64, '200.0'), (96, '200.0'), (128, '200.0'), (144, '100.0')]:
        r = load_run(D, h, bm); Ds.append(D); es.append(r['e_lc'][np.argmin(abs(r['betas'] - 100))])
    es = np.array(es)
    ax.plot(1 / np.array(Ds), 1e4 * (es - ref), 'o-', color=c, ms=3, lw=0.8, label=r'$h=%s$' % ('0' if h == '0.0' else '2.25'))
ax.axhline(0, color=INK, lw=0.6); ax.text(0.031, 0.25, r'$T{=}0$ energy [7]', fontsize=6, ha='right')
ax.set(xlim=(0, 0.033), xlabel=r'$1/D$', ylabel=r'$(e-e^{[7]})\times10^4/J$'); ax.legend(fontsize=6, loc='lower left')
panel_label(ax, 'c', x=-0.24)
fig.savefig(OUT + 'S1_accuracy.pdf'); fig.savefig(SCR + 's1.png', dpi=200)

# ---------- S2: six-site vs two-site unit cell ----------
fig, axs = plt.subplots(1, 2, figsize=(COL2 * 0.72, 2.0), gridspec_kw=dict(wspace=0.38))
cc = chi_colors([32, 48, 64])
for k, h in enumerate(['0.0', '2.25']):
    ax = axs[k]
    for D in (32, 48, 64):
        for bm in ('100.0', '200.0'):
            f6 = f'{ROOT}/ThermalStateResultsSymmetryBreaking/BPChi{D}h{h}Beta{bm}.npz'
            if os.path.exists(f6): break
        if not os.path.exists(f6): continue
        d6 = np.load(f6); b6 = d6['betas'][1:]
        # six-site file: e excludes Zeeman; magnetization stored as sum_18 <Z> / 6 = 3 <Z>
        mz6 = -d6['bp_szs'][1:] / 3
        e6 = d6['bp_es'][1:] - float(h) * np.abs(mz6) / 2
        r2 = load_run(D, h, '200.0') if os.path.exists(f'{ROOT}/ThermalStateResultsFullDiagram/BPChi{D}h{h}Beta200.0V2.npz') else None
        if r2 is None: continue
        e2 = np.interp(b6, r2['betas'], r2['e'])
        mm = (b6 > 0.5); ax.plot(1 / b6[mm], np.abs(e6 - e2)[mm], color=cc[D], lw=1.0, label=r'$D=%d$' % D)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set(xlim=(5e-3, 2), ylim=(1e-9, 1e-2), xlabel=r'$T/J$')
    ax.set_title(r'$h=%s$' % ('0' if h == '0.0' else '2.25J'), fontsize=7.5)
    if k == 0: ax.set_ylabel(r'$|e_{\rm 6\,site}-e_{\rm 2\,site}|/J$')
    ax.legend(fontsize=6, loc='upper right')
    panel_label(ax, 'ab'[k], x=-0.2)
fig.savefig(OUT + 'S2_sixsite.pdf'); fig.savefig(SCR + 's2.png', dpi=200)

# ---------- S3: BP correlation length ----------
src = open('/mnt/home/jtindall/Documents/Ruby/Plot_Antonio.py').read()
dx = np.array(ast.literal_eval(re.search(r'diagonal_xis = (\[.*?\])', src).group(1)))
hx = np.array(ast.literal_eval(re.search(r'horizontal_xis = (\[.*?\])', src).group(1)))
fig, ax = plt.subplots(1, 1, figsize=(COL1, 2.1))
for h, c in [('0.0', BLUE), ('2.25', AQUA), ('2.025', ORANGE)]:
    for D, kind, ls in [(96, 'CorrLength', '-'), (196, 'CorrLength', (0, (2.5, 1.2)))]:
        bm = '200.0' if D == 96 else '100.0'
        try: r = load_run(D, h, bm, kind=kind)
        except Exception: continue
        if 'xi' not in r: continue
        m = r['betas'] > 0.5
        ax.plot(1 / r['betas'][m], r['xi'][m], color=c, lw=1.0, ls=ls, label=r'$h=%s$, $D=%d$' % ({'0.0': '0', '2.25': '2.25', '2.025': '2.025'}[h], D))
ax.set_xscale('log'); ax.set(xlim=(5e-3, 2), ylim=(0, 2.6), xlabel=r'$T/J$', ylabel=r'$\xi_{\rm BP}/a$'); ax.legend(fontsize=5.8, loc='upper right', ncol=1)
fig.savefig(OUT + 'S3_corrlength.pdf'); fig.savefig(SCR + 's3.png', dpi=200)

# ---------- S4: 1/3 plateau ----------
fig, axs = plt.subplots(1, 2, figsize=(COL2 * 0.72, 2.0), gridspec_kw=dict(wspace=0.36))
cc = chi_colors([64, 96, 128])
for D, bm in [(64, '500.0'), (96, '200.0'), (128, '100.0')]:
    f = f'{ROOT}/ThermalStateResults/BPChi{D}h1.83Beta{bm}.npz'
    d = np.load(f); bb = d['betas']; cv, s = thermo(bb, d['bp_es'])
    mm = bb[1:] < 250; axs[0].plot(1 / bb[1:][mm], cv[1:][mm], color=cc[D], lw=1.0, label=r'$D=%d$' % D)
    axs[1].plot(1 / bb[1:], s[1:], color=cc[D], lw=1.0)
for ax in axs: ax.set_xscale('log'); ax.set_xlim(4e-3, 10); ax.set_xlabel(r'$T/J$')
axs[0].set(ylim=(0, 0.3), ylabel=r'$C$'); axs[0].legend(fontsize=6, loc='upper left'); axs[0].text(0.95, 0.9, r'$h=1.83J$', transform=axs[0].transAxes, ha='right', fontsize=7)
axs[1].set(ylim=(0, 0.72), ylabel=r'$s$')
panel_label(axs[0], 'a', x=-0.18); panel_label(axs[1], 'b', x=-0.18)
fig.savefig(OUT + 'S4_onethird.pdf'); fig.savefig(SCR + 's4.png', dpi=200)
