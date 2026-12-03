from jstyle import *
setup()
def at(r, key, T): return r[key][np.argmin(abs(r['betas'] - 1 / T))]
runs = {64: load_run(64, '0.0', '200.0'), 96: load_run(96, '0.0', '200.0'), 128: load_run(128, '0.0', '200.0'), 144: load_run(144, '0.0', '100.0')}

# ---------------- Fig. 1 panel C: entropy density at h = 0 ----------------
fig, ax = plt.subplots(figsize=(5.6, 5.4))
r = runs[128]; T = 1 / r['betas'][1:]
ax.plot(T, r['s'][1:], color=dcol([1])[1] if False else '#a11a5b', label=r'${\rm BP}\ D=128$')
ax.plot(T, r['s_lc'][1:], color='black', ls='dotted', label=r'${\rm Loop\ corrected}$')
ax.axhline(np.log(2), color=GRAY, ls='dashed', lw=2); ax.text(4, np.log(2) + 0.012, r'$\ln(2)$', fontsize=fs - 2)
ax.set_xscale('log'); ax.set_xlim(5e-3, 10); ax.set_ylim(0, 0.75)
ax.set_xlabel(r'${\rm Temperature}\ T/J$'); ax.set_title(r'${\rm Entropy\ Density}$', fontsize=fs + 2)
ax.legend(loc='lower right', fontsize=fs - 4, bbox_to_anchor=(1.0, 0.12))
ia = inset(ax, [0.11, 0.5, 0.37, 0.33])
Ds = np.array(sorted(runs))
ia.plot(1 / Ds, [at(runs[D], 's', 0.01) for D in Ds], 'o-', color='#a11a5b', ms=8, lw=2)
ia.plot(1 / Ds, [at(runs[D], 's_lc', 0.01) for D in Ds], 's:', color='black', ms=8, lw=2)
ia.axhline(S0_BETHE, color='#a11a5b', lw=1.5, ls='dashed'); ia.axhline(S0_EXACT, color='black', lw=1.5, ls='dashed')
ia.text(0.0004, S0_EXACT + 0.0008, r'$\lambda/3$', fontsize=fs - 5)
ia.text(0.0004, S0_BETHE + 0.0008, r'$\lambda_{\rm B}/3$', fontsize=fs - 5, color='#a11a5b')
ia.set_xlim(0, 0.017); ia.set_ylim(0.031, 0.058); ia.set_xticks([0, 1 / 128, 1 / 64]); ia.set_xticklabels([r'$0$', r'$\frac{1}{128}$', r'$\frac{1}{64}$'], fontsize=fs - 5)
ia.set_yticks([]); ia.set_xlabel(r'$1/D$', fontsize=fs - 4, labelpad=-2); ia.set_title(r'$s(T{=}0.01J)$', fontsize=fs - 4, pad=3)
save(fig, 'Fig1C_entropy')

# ---------------- Fig. 2: specific heat and free energy at h = 0 ----------------
fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.0), gridspec_kw=dict(wspace=0.36))
ax = axs[0]
cruns = {16: ('100.0', 'ComputedLogZ'), 64: ('200.0', 'V2'), 96: ('200.0', 'V2'), 196: ('100.0', 'CorrLength')}
cc = dcol(cruns)
for D, (bm, kind) in cruns.items():
    rr = load_run(D, '0.0', bm, kind=kind); T = 1 / rr['betas'][1:]
    ax.plot(T, rr['cv'][1:], color=cc[D], label=r'$D=%d$' % D)
ax.set_xscale('log'); ax.set_xlim(1e-2, 60); ax.set_ylim(-0.02, 0.76)
ax.set_xlabel(r'${\rm Temperature}\ T/J$'); ax.set_title(r'${\rm Specific\ Heat}$', fontsize=fs + 2)
ax.legend(loc='lower left', bbox_to_anchor=(0.3, 0.37), fontsize=fs - 5, ncol=2, columnspacing=0.6, handlelength=1.2, borderaxespad=0)
zoombox(ax, 0.025, 0.05, -0.015, 0.27)
ia = inset(ax, [0.56, 0.66, 0.41, 0.3])
rr = runs[128]; bb = rr['betas']; c = -bb**2 * np.gradient(rr['e'], bb[1] - bb[0], edge_order=2)
m = (bb >= 20) & (bb <= 40)
ia.semilogy(bb[m], c[m] / bb[m]**2, color=cc[196])
p = np.polyfit(bb[m], np.log(c[m] / bb[m]**2), 1)
ia.semilogy(bb[m], np.exp(np.polyval(p, bb[m])), color='black', ls='dashed', lw=1.5, label=r'$\Delta_s = %.2f J$' % -p[0])
ia.set_xlim(20, 40); ia.set_xticks([20, 40]); ia.set_xlabel(r'$\beta J$', fontsize=fs - 4, labelpad=-8)
ia.set_ylabel(r'$C_v/\beta^2$', fontsize=fs - 4); ia.legend(fontsize=fs - 6, loc='upper right', framealpha=0)
label(ax, 'A')

ax = axs[1]
ec = REF_ES[0]
cf = dcol([96, 128, 144])
for D in (96, 128, 144):
    rr = runs[D]; T = 1 / rr['betas'][1:]
    ax.plot(T, 1e4 * (-rr['logz_lc'][1:] / rr['betas'][1:] - ec), color=cf[D], label=r'$D=%d$' % D)
d = np.load(f'{ROOT}/ThermalStateResults/BPChi128h0.0Beta500.0.npz'); bb = d['betas']; _, s_ = thermo(bb, d['bp_es'])
m = bb > 190; ax.plot(1 / bb[m], 1e4 * (d['bp_es'][m] - s_[m] / bb[m] - ec), color=cf[128], ls='dotted', lw=2.5)
ax.axhline(0, color=GRAY, ls='dashed', lw=2)
ax.text(0.0138, 0.5, r'${\rm Simplex\ crystal\ (Ref.\ [7])}$', fontsize=fs - 4, ha='center')
ax.axvline(3.8e-3, color='black', lw=1.5)
ax.axvspan(2e-3, 3.8e-3, color='lightgray', alpha=0.45, lw=0)
ax.text(3.5e-3, -8.6, r'$T^{*}$', fontsize=fs, ha='right')
ax.set_xlim(2e-3, 0.025); ax.set_ylim(-10, 2.2)
ax.set_xlabel(r'${\rm Temperature}\ T/J$'); ax.set_ylabel(r'$(f - e_{c})\times 10^{4}/J$')
ax.set_title(r'${\rm Free\ Energy}$', fontsize=fs + 2)
ax.legend(loc='lower left', fontsize=fs - 3, bbox_to_anchor=(0.12, 0.0))
label(ax, 'B')
save(fig, 'Fig2_new')
