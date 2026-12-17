from style import *; from ruby_data import *; from features import *
import numpy as np, matplotlib.pyplot as plt
from scipy.signal import savgol_filter
setup()
SCR = '/tmp/claude-2043/-mnt-home-jtindall-Documents-Ruby/d851243a-3588-4a97-9d36-1fc35050bc84/scratchpad/'
EC = REF_ES[0]   # Ref. [7] simplex-crystal energy at h=0

runs = {64: load_run(64, '0.0', '200.0'), 96: load_run(96, '0.0', '200.0'), 128: load_run(128, '0.0', '200.0'), 144: load_run(144, '0.0', '100.0')}
cc = chi_colors(runs)

# =============== Fig. 1 right-hand panels: (c) entropy, (d) RDM spectrum + energy-scale ladder ===============
fig = plt.figure(figsize=(3.85, 2.15))
g = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[1, 1], wspace=0.42, hspace=0.62)
ax = fig.add_subplot(g[:, 0])
for D, r in runs.items():
    T = 1 / r['betas'][1:]
    ax.plot(T, r['s'][1:], color=cc[D], lw=1.0)
    ax.plot(T, r['s_lc'][1:], color=cc[D], lw=1.0, ls=(0, (2.5, 1.2)))
ax.axhline(np.log(2), color=MUTED, lw=0.6, ls=':'); ax.text(0.3, np.log(2) - 0.06, r'$\ln 2$', fontsize=7, color=INK2)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), ylim=(0, 0.72), xlabel=r'$T/J$', ylabel=r'entropy density $s$')
ax.axvspan(5e-3, 0.0655, color=LIQ, lw=0, zorder=0)
ax.text(0.018, 0.115, 'simplex liquid', fontsize=6.2, color=BLUE, ha='center')
ax.plot([], [], color=INK2, lw=1, label='BP'); ax.plot([], [], color=INK2, lw=1, ls=(0, (2.5, 1.2)), label='loop corr.')
ax.legend(loc='lower right', fontsize=6.3)
# inset: low-T entropy vs 1/D -> Bethe (BP) and honeycomb (loop corrected) dimer values
ins = ax.inset_axes([0.17, 0.4, 0.4, 0.36]); inset_style(ins)
Ds = np.array(sorted(runs)); x = 1 / Ds
sbp = [runs[D]['s'][np.argmin(abs(runs[D]['betas'] - 100))] for D in Ds]
slc = [runs[D]['s_lc'][np.argmin(abs(runs[D]['betas'] - 100))] for D in Ds]
ins.plot(x, sbp, 'o-', color=INK2, ms=2.6, lw=0.7, mfc='white', mew=0.7)
ins.plot(x, slc, 's-', color=BLUE, ms=2.6, lw=0.7)
ins.axhline(S0_BETHE, color=INK2, lw=0.6, ls='--'); ins.axhline(S0_EXACT, color=BLUE, lw=0.6, ls='--')
ins.text(0.0004, S0_EXACT + 0.0006, r'honeycomb', fontsize=5.3, color=BLUE, ha='left', va='bottom')
ins.text(0.0004, S0_BETHE + 0.0006, r'Bethe', fontsize=5.3, color=INK2, ha='left', va='bottom')
ins.set_xlim(0, 0.0175); ins.set_ylim(0.032, 0.0575); ins.set_xticks([0, 1/128, 1/64]); ins.set_xticklabels(['0', r'$\tfrac{1}{128}$', r'$\tfrac{1}{64}$'])
ins.set_yticks([0.035, 0.045, 0.055]); ins.set_yticklabels(['.035', '.045', '.055'])
ins.set_xlabel(r'$1/D$', fontsize=6, labelpad=0); ins.set_title(r'$s(T{=}0.01J)$', fontsize=6, pad=1.5)
panel_label(ax, 'c', x=-0.2)

# (d) upper: RDM eigenvalues for a simplex pair at T = 0.005J (BP, D = 96)
eigs = np.flip(np.array([5.2666986803735555e-5, 5.272127382874651e-5, 5.274591965505871e-5, 5.275750667342314e-5, 5.2763245391173543e-5, 5.2773199476370234e-5, 5.2775985222046356e-5, 0.00010372420486649065, 0.00010381630837348057, 0.00010393131289699781, 0.00010395234696060239, 0.00010399396375674014, 0.00024257156645453832, 0.00024272686711979287, 0.0002427534986536865, 0.0004985676317275169, 0.000518664658297339, 0.0005187201668062209, 0.0005187452140080748, 0.0005188262453719685, 0.0005188595696794071, 0.0009879517196742208, 0.000988119875838141, 0.0009885018029721848, 0.000988637643314726, 0.0009888007143360046, 0.002367679410924416, 0.0023680726331359965, 0.0023682732236806527, 0.00257438786778628, 0.0025747135883266814, 0.0025748553867710883, 0.002577283681899025, 0.002577623373166826, 0.0025777708087634846, 0.002825885991793467, 0.0028260009637395608, 0.002826684410741435, 0.002826812982145377, 0.002828323633038143, 0.0028284840268011117, 0.0028297885167612308, 0.0028298759563574897, 0.0028308194184218857, 0.0028308222999833426, 0.004506124591510983, 0.0045066809299551275, 0.00450763045042207, 0.009923405935377015, 0.009924292787199711, 0.009926106365938934, 0.024209781940359193, 0.024213937035854324, 0.0286024241119434, 0.02860269882845034, 0.02860371483888514, 0.028605320641889285, 0.028606033241342674, 0.02860812105748642, 0.08484673931879516, 0.08484756453821304, 0.08484946250869617, 0.08668106288090285, 0.3349336703943823]))
a1 = fig.add_subplot(g[0, 1])
n = np.arange(1, len(eigs) + 1)
a1.plot(n[:1], eigs[:1], '*', ms=7, color=BLUE, mec='white', mew=0.4)
a1.plot(n[1:5], eigs[1:5], 'o', ms=3, color=ORANGE, mec='white', mew=0.3)
a1.plot(n[5:24], eigs[5:24], 'o', ms=2.2, color=MUTED, mec='none')
a1.axhline(1/3, color=BLUE, lw=0.5, ls=':'); a1.axhline(1/12, color=ORANGE, lw=0.5, ls=':')
a1.set(xlim=(0, 24), ylim=(-0.02, 0.38)); a1.set_yticks([0, 1/12, 1/3]); a1.set_yticklabels(['0', r'$\tfrac{1}{12}$', r'$\tfrac{1}{3}$'])
a1.set_xticks([1, 5, 10, 15, 20]); a1.set_xlabel(r'index $i$', labelpad=0.5); a1.set_ylabel(r'$\lambda_i$', labelpad=0)
a1.text(2.4, 0.33, r'$|\psi_1\rangle$: paired', fontsize=6, color=BLUE, va='center')
panel_label(a1, 'd', x=-0.22)

# (d) lower: hierarchy of energy scales at h = 0
a2 = fig.add_subplot(g[1, 1])
a2.set_xscale('log'); a2.set_xlim(1.5e-3, 1.5); a2.set_ylim(0, 1)
for sp in ['left', 'right', 'top']: a2.spines[sp].set_visible(False)
a2.tick_params(left=False, labelleft=False, right=False, top=False, which='both')
a2.axvspan(3.8e-3, 0.0655, color=LIQ, lw=0)
scales = [(3.8e-3, r'$T^{*}$', INK2, 0.78), (0.0655, r'$T_f$', BLUE, 0.78), (0.2, r'$\Delta_s$', ORANGE, 0.78), (0.43, r'$\;\;\Delta_t$', AQUA, 0.78)]
for xv, lab, c, y in scales:
    a2.plot([xv, xv], [0.05, 0.62], color=c, lw=1.4, solid_capstyle='butt')
    a2.text(xv, y, lab, color=c, fontsize=7.2, ha='center', va='bottom')
a2.plot([0.15, 0.25], [0.33, 0.33], color=ORANGE, lw=0.8); [a2.plot([v, v], [0.27, 0.39], color=ORANGE, lw=0.8) for v in (0.15, 0.25)]
a2.text(0.012, 0.25, 'liquid', fontsize=6.2, color=BLUE, ha='center')
a2.set_xlabel(r'energy scale $/J$', labelpad=1)
fig.savefig(OUT + 'Fig1_right.pdf'); fig.savefig(SCR + 'fig1r.png', dpi=220)

# =============== Fig. 2: h = 0 thermodynamics ===============
fig, axs = plt.subplots(2, 1, figsize=(COL1, 3.9), gridspec_kw=dict(hspace=0.42, height_ratios=[1, 1]))
ax = axs[0]
cruns = {16: ('16', '100.0', 'ComputedLogZ'), 64: ('64', '200.0', 'V2'), 96: ('96', '200.0', 'V2'), 128: ('128', '200.0', 'V2'), 196: ('196', '100.0', 'CorrLength')}
cc2 = chi_colors(cruns)
for D, (_, bm, kind) in cruns.items():
    r = load_run(D, '0.0', bm, kind=kind); T = 1 / r['betas'][1:]
    ax.plot(T, r['cv'][1:], color=cc2[D], lw=1.0, label=r'$D=%d$' % D)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 30), ylim=(0, 0.62), xlabel=r'$T/J$', ylabel=r'specific heat $C$')
ax.legend(loc='upper left', fontsize=6.2, ncol=1, handlelength=1.2, bbox_to_anchor=(0.0, 0.97))
ax.axvline(0.0655, color=BLUE, lw=0.5, ls=':'); ax.text(0.07, 0.56, r'$T_f$', fontsize=7, color=BLUE)
# inset: C and chi_m on a log scale vs beta -> distinct activation energies
ins = ax.inset_axes([0.62, 0.46, 0.35, 0.48]); inset_style(ins)
hs_, b_, E_, M_, CV_, S_ = load_heatmaps()
chim = M_[:, 1] / hs_[1]
r = load_run(128, '0.0', '200.0'); bb = r['betas']; c = -bb**2 * np.gradient(r['e'], bb[1] - bb[0], edge_order=2)
m = (bb > 15) & (bb < 62); ins.semilogy(bb[m], c[m] / np.interp(25, bb, c), color=ORANGE, lw=1.0)
m2 = (b_ > 15) & (b_ < 44); ins.semilogy(b_[m2], chim[m2] / np.interp(25, b_, chim), color=AQUA, lw=1.0)
xx = np.linspace(25, 62, 10); ins.semilogy(xx, np.exp(-0.17 * (xx - 25)) * 0.9, color=ORANGE, lw=0.6, ls='--')
xx = np.linspace(25, 45, 10); ins.semilogy(xx, np.exp(-0.43 * (xx - 25)) * 0.9, color=AQUA, lw=0.6, ls='--')
ins.text(50, 0.09, r'$C$', color=ORANGE, fontsize=6.5); ins.text(30, 4e-4, r'$\chi_m$', color=AQUA, fontsize=6.5)
ins.text(40, 1e-6, r'$e^{-0.43\beta}$', color=AQUA, fontsize=5.5); ins.text(44, 3e-4, r'$e^{-0.17\beta}$', color=ORANGE, fontsize=5.5)
ins.set_xlim(15, 62); ins.set_ylim(1e-7, 30); ins.set_xlabel(r'$\beta J$', fontsize=6, labelpad=0); ins.set_yticks([1e-6, 1e-3, 1])
panel_label(ax, 'a', x=-0.13)

# (b) free energy of the liquid relative to the simplex crystal of Ref. [7]
ax = axs[1]
for D, r in [(D, runs[D]) for D in (96, 128, 144)]:
    T = 1 / r['betas'][1:]
    f_lc = -r['logz_lc'][1:] / r['betas'][1:]; f_bp = -r['logz'][1:] / r['betas'][1:]
    ax.plot(T, 1e4 * (f_lc - EC), color=cc[D], lw=1.1, label=r'$D=%d$' % D)
    ax.plot(T, 1e4 * (f_bp - EC), color=cc[D], lw=0.7, ls=(0, (2.5, 1.2)))
# supercooled continuation: D = 128 cooled to T = 0.002 (BP)
d = np.load(f'{ROOT}/ThermalStateResults/BPChi128h0.0Beta500.0.npz'); bb = d['betas']; cv_, s_ = thermo(bb, d['bp_es'])
m = bb > 150; ax.plot(1 / bb[m], 1e4 * (d['bp_es'][m] - s_[m] / bb[m] - EC), color=cc[128], lw=0.9, ls=':')
TT = np.linspace(0.0015, 0.03, 50)
ax.axhline(0, color=INK, lw=0.7); ax.text(0.0205, 0.35, r'simplex crystal, $e_c$ [7]', fontsize=6.5, color=INK, ha='center')
ax.plot(TT, 1e4 * (1.99e-4 - S0_EXACT * TT), color=RED, lw=0.6, ls='--')
ax.axvspan(3.4e-3, 4.5e-3, color=RED, alpha=0.12, lw=0); ax.axvline(3.8e-3, color=RED, lw=0.6)
ax.text(3.3e-3, -9.2, r'$T^{*}$', color=RED, fontsize=7.5, ha='right')
ax.text(0.0235, -1.6, r'liquid favored', fontsize=6.6, color=BLUE, ha='center')
ax.text(0.0021, 1.4, 'supercooled', fontsize=6, color=cc[128], rotation=0)
ax.set(xlim=(0.0018, 0.03), ylim=(-10, 2.6), xlabel=r'$T/J$', ylabel=r'$(f_{\rm liq}-e_c)\times 10^{4}/J$')
ax.plot([], [], color=INK2, lw=1.1, label='loop corr.'); ax.plot([], [], color=INK2, lw=0.7, ls=(0, (2.5, 1.2)), label='BP')
ax.legend(loc='lower left', fontsize=6.2, handlelength=1.3, ncol=1, bbox_to_anchor=(0.06, 0.0))
panel_label(ax, 'b', x=-0.13)
fig.savefig(OUT + 'Fig2_h0.pdf'); fig.savefig(SCR + 'fig2.png', dpi=220)
