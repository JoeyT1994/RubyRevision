"""Fig. 1C (entropy) and 1D (simplex-pair RDM spectrum) in the style of the original Fig. 1 panels."""
import sys; sys.path.insert(0, '/mnt/home/jtindall/Documents/Ruby/analysis')
import numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from ruby_data import *
OUT = '/mnt/home/jtindall/Documents/Ruby/FiniteT_Ruby_Lattice/resub/Figures/'
SCR = '/tmp/claude-2043/-mnt-home-jtindall-Documents-Ruby/d851243a-3588-4a97-9d36-1fc35050bc84/scratchpad/'
CRIMSON, MINT, LAV, BLUE, GREY = '#a82e5f', '#91e1c6', '#9a7fdc', '#324ab9', '#808080'
mpl.rcParams.update({
    'text.usetex': True, 'font.family': 'serif', 'text.latex.preamble': r'\usepackage{amsmath}',
    'font.size': 10, 'axes.labelsize': 10.5, 'axes.titlesize': 10.5, 'legend.fontsize': 8, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'axes.linewidth': 1.3, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0, 'xtick.major.size': 4, 'ytick.major.size': 4,
    'xtick.minor.size': 2, 'ytick.minor.size': 2, 'legend.frameon': True, 'legend.fancybox': True, 'legend.framealpha': 1,
    'legend.edgecolor': '#cccccc', 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42})
def save(fig, name): fig.savefig(OUT + name + '.pdf'); fig.savefig(SCR + name + '.png', dpi=200)
def at(r, key, T):   # nearest beta at which the quantity is available (D = 196 LC starts at beta = 100.2)
    ok = np.isfinite(r[key]); return r[key][ok][np.argmin(abs(r['betas'][ok] - 1 / T))]

# ---------------- C: entropy density ----------------
runs = {96: load_run(96, '0.0', '200.0'), 128: load_run(128, '0.0', '200.0'), 144: load_run(144, '0.0', '100.0'), 196: load_196('0.0')}
fig, ax = plt.subplots(figsize=(2.05, 2.0))
r = runs[128]; T = 1 / r['betas'][1:]
ax.axhline(np.log(2), color=GREY, lw=1.3, ls='--'); ax.text(8, np.log(2) + 0.012, r'$\ln 2$', ha='right', va='bottom', fontsize=9)
ax.plot(T, r['s'][1:], color=CRIMSON, lw=1.6, label=r'BP')
ax.plot(T, r['s_lc'][1:], color='k', lw=1.5, ls=':', label='Loop corr.')
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), ylim=(0, 0.8), xlabel=r'Temperature $T/J$')
ax.set_yticks([0, 0.2, 0.4, 0.6])
ax.set_title('Entropy Density')
ax.legend(loc='lower right', handlelength=1.6, borderpad=0.35)
ia = ax.inset_axes([0.08, 0.42, 0.44, 0.38])
Ds = np.array(sorted(runs))
for y, c, ls, lab, va, dy in ((S0_EXACT, GREY, '--', r'$\lambda/3$', 'bottom', 0.0002), (S0_LC1, 'k', ':', r'$\lambda_{\rm B}/3 + W_6$', 'bottom', 0.0002),
                              (S0_BETHE, CRIMSON, ':', r'$\lambda_{\rm B}/3$', 'top', -0.0002)):
    ia.axhline(y, color=c, lw=1.0, ls=ls); ia.text(0.0003, y + dy, lab, color=c, fontsize=6.3, va=va, ha='left')
ia.plot(1 / Ds, [at(runs[D], 's', 0.01) for D in Ds], 'o-', color=CRIMSON, ms=3, lw=1.0, mec='k', mew=0.4)
ia.plot(1 / Ds, [at(runs[D], 's_lc', 0.01) for D in Ds], 's:', color='k', ms=2.8, lw=1.0)
ia.set_xlim(0, 0.0112); ia.set_ylim(0.0415, 0.0565); ia.set_xticks([0, 1 / 96]); ia.set_xticklabels([r'$0$', r'$1/96$'])
ia.set_yticks([]); ia.tick_params(labelsize=7, length=2.5, width=0.8)
for sp in ia.spines.values(): sp.set_linewidth(1.0)
ia.set_xlabel(r"$1/D$", fontsize=7.5, labelpad=-1)
save(fig, 'Fig1C_entropy_v3')

# ---------------- D: heat capacity versus D, with the low temperature gap fit ----------------
import seaborn as sns
cruns = {16: ('100.0', 'ComputedLogZ'), 64: ('200.0', 'V2'), 96: ('200.0', 'V2'), 196: ('100.0', 'CorrLength')}
cols = dict(zip(cruns, [sns.color_palette('rocket', as_cmap=True)(x) for x in np.linspace(0.05, 0.7, 4)]))
fig, ax = plt.subplots(figsize=(2.05, 2.0))
for D, (bm, kind) in cruns.items():
    r = load_run(D, '0.0', bm, kind=kind); T = 1 / r['betas'][1:]
    ax.plot(T, r['cv'][1:], color=cols[D], lw=1.5, label=r'$D = %d$' % D)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), ylim=(-0.01, 0.65), xlabel=r'Temperature $T/J$')
ax.set_yticks([0, 0.2, 0.4, 0.6]); ax.set_title('Heat Capacity')
ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.315), handlelength=1.0, borderpad=0.25, labelspacing=0.1, fontsize=6, handletextpad=0.4)
r = load_run(196, '0.0', '100.0', kind='CorrLength'); b = r['betas']; m = (b > 20) & (b < 40)
p = np.polyfit(b[m], np.log(r['cv'][m] / b[m] ** 2), 1); gap = -p[0]
ax.fill_between([1 / 40, 1 / 20], -0.01, 0.27, color='whitesmoke', zorder=0)
ia = ax.inset_axes([0.42, 0.71, 0.43, 0.26]); ia.set_facecolor('whitesmoke'); ia.yaxis.tick_right(); ia.yaxis.set_label_position('right')
ia.semilogy(b[m], r['cv'][m] / b[m] ** 2, color=cols[196], lw=1.5)
ia.semilogy(b[m], np.exp(np.polyval(p, b[m])), 'k--', lw=0.9)
ia.text(0.97, 0.93, r'$\Delta_s = %.2fJ$' % gap, transform=ia.transAxes, ha='right', va='top', fontsize=6)
ia.set_xlim(19, 41); ia.set_xticks([20, 40]); ia.tick_params(labelsize=6.5, length=2.5, width=0.8, which='both'); ia.minorticks_off()
ia.set_xlabel(r'$\beta J$', fontsize=6.5, labelpad=-5); ia.set_ylabel(r'$C_v/\beta^2$', fontsize=7, labelpad=1)
for sp in ia.spines.values(): sp.set_linewidth(1.0)
save(fig, 'Fig1D_cv_v3')
print('gap', gap)

# ---------------- E: eigenvalues of the reduced density matrix of a simplex pair, T = 0.005J ----------------
eigs = np.flip(np.array([5.2666986803735555e-5, 5.272127382874651e-5, 5.274591965505871e-5, 5.275750667342314e-5, 5.2763245391173543e-5, 5.2773199476370234e-5, 5.2775985222046356e-5, 0.00010372420486649065, 0.00010381630837348057, 0.00010393131289699781, 0.00010395234696060239, 0.00010399396375674014, 0.00024257156645453832, 0.00024272686711979287, 0.0002427534986536865, 0.0004985676317275169, 0.000518664658297339, 0.0005187201668062209, 0.0005187452140080748, 0.0005188262453719685, 0.0005188595696794071, 0.0009879517196742208, 0.000988119875838141, 0.0009885018029721848, 0.000988637643314726, 0.0009888007143360046, 0.002367679410924416, 0.0023680726331359965, 0.0023682732236806527, 0.00257438786778628, 0.0025747135883266814, 0.0025748553867710883, 0.002577283681899025, 0.002577623373166826, 0.0025777708087634846, 0.002825885991793467, 0.0028260009637395608, 0.002826684410741435, 0.002826812982145377, 0.002828323633038143, 0.0028284840268011117, 0.0028297885167612308, 0.0028298759563574897, 0.0028308194184218857, 0.0028308222999833426, 0.004506124591510983, 0.0045066809299551275, 0.00450763045042207, 0.009923405935377015, 0.009924292787199711, 0.009926106365938934, 0.024209781940359193, 0.024213937035854324, 0.0286024241119434, 0.02860269882845034, 0.02860371483888514, 0.028605320641889285, 0.028606033241342674, 0.02860812105748642, 0.08484673931879516, 0.08484756453821304, 0.08484946250869617, 0.08668106288090285, 0.3349336703943823]))
n = np.arange(1, len(eigs) + 1)
cls = [(np.r_[0], '*', 9, MINT, r'$-0.381$'), (np.r_[13:16], 's', 4.5, LAV, r'$-0.147$'), (np.r_[16:19], '^', 5, BLUE, r'$-0.285$'),
       (np.r_[1:13, 19:24], 'o', 4.5, CRIMSON, r'$0$')]
fig, ax = plt.subplots(figsize=(1.62, 2.0))
ax.axhline(1/3, color=GREY, lw=1.0, ls=':', zorder=0); ax.axhline(1/12, color=GREY, lw=1.0, ls=':', zorder=0)
for idx, mk, ms, c, lab in cls:
    ax.plot(n[idx], eigs[idx], mk, ms=ms, color=c, mec='k', mew=0.5, ls='none', label=lab)
ax.set(xlim=(0, 24.5), ylim=(-0.015, 0.36)); ax.set_xticks([1, 7, 13, 19])
ax.set_yticks([0, 1/12, 1/3]); ax.set_yticklabels([r'$0$', r'$1/12$', r'$1/3$'])
ax.set_ylabel(r'$\lambda_i$', labelpad=1); ax.set_xlabel(r'$i$', labelpad=1)
ax.set_title('Simplex Pair RDM')
ax.legend(loc='center right', bbox_to_anchor=(1, 0.6), title=r'$\langle \mathbf{S}_a\cdot\mathbf{S}_b\rangle$', fontsize=7, title_fontsize=7.5, handletextpad=0.2, labelspacing=0.35, borderpad=0.35)
save(fig, 'Fig1E_rdm_v3')
