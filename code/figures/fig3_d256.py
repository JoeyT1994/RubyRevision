"""Main-text plateau figure: A gaps across the m_z = 0 and 1/2 plateaus, B carrier spin, C entropy at T = 0.005J
All panels from the D = 256 field scan (step 0.005, Float64 readout; data/resubmission/scan256). Fields that have not
finished are skipped, so the script can be run while the scan is in progress. Output: preview/Fig4_stab_D256.pdf."""
from astyle import *
from scipy.optimize import brentq, least_squares
R = RESUB + ''

import os, glob
from scipy.integrate import cumulative_trapezoid
fmt = lambda x: (lambda t: t if '.' in t else t + '.0')(('%.3f' % x).rstrip('0').rstrip('.'))      # Julia's float printing: 0.25, 1.0
def load256(h):
    """D = 256 run at field h (string): betas, |m_z|, energy and the per-spin loop correction Delta, interpolated between
    the temperatures where the loop weight was sampled (20-45 and 194-206; nan outside)."""
    fs = glob.glob(f'{R}/scan256/Fresh_Chi256h{h}Beta0.0to*_fast.npz') if h != '0.0' else sorted(glob.glob(f'{R}/h0_consistent/dt0.005/Fresh_Chi256h0.0Beta*_fast.npz'), key=lambda f: float(f.split('Beta')[1].split('to')[0]))
    if not fs: return None
    d = [np.load(f) for f in fs]; bb = np.concatenate([x['betas'] for x in d]); k = np.r_[True, np.diff(bb) > 1e-9]
    cat = lambda key: np.concatenate([x[key] for x in d])[k]
    bb, dl0 = bb[k], cat('delta_lc') / 3; dl = np.full(len(bb), np.nan)
    for lo, hi in ((20, 45), (194, 206)):
        m = np.isfinite(dl0) & (bb >= lo - 1e-6) & (bb <= hi + 1e-6); w = (bb >= lo - 1e-6) & (bb <= hi + 1e-6)
        if m.sum() > 3: dl[w] = np.polyval(np.polyfit(bb[m], dl0[m], 1), bb[w]) if lo > 100 else np.interp(bb[w], bb[m], dl0[m])
    return dict(b=bb, m=np.abs(cat('bp_szs')), e=cat('bp_es'), dl=dl, done=bb[-1])
FLOOR = 3e-7

def depletion_gap(beta, dm, lo=1e-6, hi=1e-3):
    """Activation gap from |m_z(T) - m_p| ~ exp(-Delta/T) in the window above the noise floor."""
    sgn = np.sign(dm[np.argmin(abs(beta - 150))])
    m = (beta > 8) & (sgn * dm > lo) & (sgn * dm < hi); idx = np.nonzero(m)[0]
    if len(idx) < 20: return np.nan, np.nan
    blk = max(np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1), key=len)
    p = np.polyfit(beta[blk], np.log(sgn * dm[blk]), 1)
    return -p[0], np.std(np.log(sgn * dm[blk]) - np.polyval(p, beta[blk]))
def gaps0(hlist):
    out = []
    for h in hlist:
        r = load256(h)
        if r is None or r['done'] < 200: continue
        fits = [depletion_gap(r['b'], r['m'], lo, hi) for lo, hi in [(1e-6, 1e-3), (3e-6, 3e-3), (1e-6, 3e-4)]]
        vals = [f[0] for f in fits if np.isfinite(f[0]) and f[1] < 0.1]
        if vals: out.append((float(h), np.mean(vals), np.ptp(vals) / 2))
    return np.array(out).reshape(-1, 3)
def two_exp(beta, dm):
    """m_z - 1/2 = A_+ exp(-beta Delta_+) - A_- exp(-beta Delta_-): spin-up particles and spin-down holes."""
    m = (beta > 15) & (np.abs(dm) > FLOOR); m &= np.arange(len(beta)) <= np.nonzero(m)[0][-1]
    bb, y = beta[m], dm[m]; sc = np.arcsinh(y / FLOOR)
    f = lambda p: np.arcsinh((np.exp(p[0] - bb * p[1]) - np.exp(p[2] - bb * p[3])) / FLOOR) - sc
    best = min((least_squares(f, [np.log(0.05), d1, np.log(0.05), d2], bounds=([-20, 0, -20, 0], [5, 1, 5, 1]))
                for d1 in (0.03, 0.08, 0.15) for d2 in (0.03, 0.08, 0.15)), key=lambda r: r.cost)
    return best.x[1], best.x[3]
R12 = {h: load256(fmt(h)) for h in np.round(np.arange(2.2, 2.501, 0.025), 3)}
H12 = np.array([h for h, r in R12.items() if r is not None and r['done'] >= 200])
G12 = np.array([two_exp(R12[h]['b'], R12[h]['m'] - 0.5) for h in H12]).reshape(-1, 2)
up = (H12 >= 2.35); dn = (H12 <= 2.4)                       # where each branch is resolved

C0, C12 = plt.get_cmap('rocket')(0.25), plt.get_cmap('rocket')(0.62)
fig = plt.figure(figsize=(19.5, 5.2))
G = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.1, 1.25], wspace=0.3)
gA = G[0].subgridspec(1, 2, wspace=0.12); gB = G[1].subgridspec(1, 2, width_ratios=[1.6, 1], wspace=0.12)
# ---------- A. gaps ----------
g0 = gaps0([fmt(x) for x in np.arange(0.1, 0.4251, 0.025)])
a1 = fig.add_subplot(gA[0]); a2 = fig.add_subplot(gA[1], sharey=a1)
x = np.linspace(0, 0.46, 10); a1.plot(x, 0.29 - x / 2, 'k--', lw=1.8, label=r'slope $= \pm\frac{1}{2}$'); a1.plot(x, 0.43 - x, color=GREY, ls=':', lw=2.2, label=r'slope $= -1$')
a1.errorbar(g0[:, 0], g0[:, 1], yerr=g0[:, 2], fmt='o', ms=10, color=C0, mec='k', mew=1, elinewidth=1.5, capsize=0)
a2.plot(H12[dn], G12[dn, 1], 's', ms=10, color=C12, mec='k', mew=1, label=r'$\downarrow$ holes')
a2.plot(H12[up], G12[up, 0], 's', ms=10, color='white', mec=C12, mew=2, label=r'$\uparrow$ particles')
a1.set(xlim=(0, 0.46), ylim=(0, 0.25), ylabel=r'$\Delta/J$'); a1.set_xticks([0, 0.2, 0.4])
a2.set(xlim=(2.17, 2.53)); a2.set_xticks([2.2, 2.35, 2.5]); a2.set_xticklabels([r'$2.2$', '', r'$2.5$']); plt.setp(a2.get_yticklabels(), visible=False)
a1.legend(loc='lower left', fontsize=fs - 5, handlelength=0.9, borderpad=0.2, labelspacing=0.12, handletextpad=0.3, borderaxespad=0.2)
eD = np.mean(G12[dn, 1] - H12[dn] / 2) if dn.any() else np.nan; eU = np.mean(G12[up, 0] + H12[up] / 2) if up.any() else np.nan      # intercepts at fixed slopes +-1/2
xx = np.linspace(2.17, 2.53, 10)
a2.plot(xx, eD + xx / 2, 'k--', lw=1.8, zorder=0); a2.plot(xx, eU - xx / 2, 'k--', lw=1.8, zorder=0)
a2.legend(loc='upper left', fontsize=fs - 4, handlelength=1.3, borderpad=0.3, labelspacing=0.2, handletextpad=0.3, ncol=1)
a1.set_title(r'$m_z = 0$', fontsize=fs - 2)
a2.set_title(r'$m_z = \frac{1}{2}$', fontsize=fs - 2)
a1.set_xlabel(r'$h/J$', x=1.04)
a1.text(1.06, 1.13, 'Magnetic Activation Energy', transform=a1.transAxes, ha='center', va='bottom', fontsize=fs + 2); label(a1, 'A', x=-0.42, y=1.13)
# ---------- B, C: D = 256, BP and loop corrected ----------
load128 = lambda h, order=None: load256(h)
def entropy128(r, T):
    bb, e = r['b'], r['e']; s = np.log(2) + bb * e - cumulative_trapezoid(e, bb, initial=0)
    B = 1 / T; w = np.isfinite(r['dl']) & (bb > B - 7); slc = np.full(len(bb), np.nan)
    if w.sum() > 3: slc[w] = s[w] + r['dl'][w] - bb[w] * np.gradient(r['dl'][w], bb[w])
    if bb[-1] < B - 1e-6: return np.nan, np.nan
    return np.interp(B, bb, s), (np.interp(B, bb[w], slc[w]) if w.sum() > 3 else np.nan)
def s_ratio(B, h1, h2, m1, m2, plateau=0.0):
    if plateau == 0.0:
        f = lambda s: np.log(np.sinh(B * s * h2) / np.sinh(B * s * h1)) - np.log(m2 / m1)
        try: return brentq(f, 0.02, 3.0)
        except ValueError: return np.nan
    return -(np.log(m2) - np.log(m1)) / (h2 - h1) / B
BW = np.arange(20, 45.01, 2.5)
def carrier(hgrid, plateau):
    runs = {h: load128(h) for h in hgrid}
    out = []
    for k in range(1, len(hgrid) - 1):
        h0, h1, h2 = hgrid[k - 1], hgrid[k], hgrid[k + 1]
        if runs[h0] is None or runs[h2] is None or runs[h1] is None: continue
        sb, sl = [], []
        for B in BW:
            if min(runs[h]['b'][-1] for h in (h0, h1, h2)) < B: continue
            mm = [np.interp(B, runs[h]['b'], runs[h]['m']) for h in (h0, h2)]
            # loop-corrected m from the field derivative of the corrected free energy, |m|_LC = |m| + (2/beta) dDelta/dh,
            # with dDelta/dh by central differences on the 0.025 J field grid (the direct expectation value of loop_obs.jl
            # omits the response of the BP messages and leaves a constant offset on the m_z = 1/2 plateau)
            ml = []
            for j in (k - 1, k + 1):
                lo, hi = max(j - 1, 0), min(j + 1, len(hgrid) - 1)
                if runs[hgrid[lo]] is None or runs[hgrid[hi]] is None: ml.append(np.nan); continue
                dD = (np.interp(B, runs[hgrid[hi]]['b'], runs[hgrid[hi]]['dl']) - np.interp(B, runs[hgrid[lo]]['b'], runs[hgrid[lo]]['dl'])) / (float(hgrid[hi]) - float(hgrid[lo]))
                ml.append(np.interp(B, runs[hgrid[j]]['b'], runs[hgrid[j]]['m']) + 2 / B * dD)
            y = (lambda v: abs(v - 0.5)) if plateau else (lambda v: v)
            sb.append(s_ratio(B, float(h0), float(h2), y(mm[0]), y(mm[1]), plateau)); sl.append(s_ratio(B, float(h0), float(h2), y(ml[0]), y(ml[1]), plateau))
        if sb: out.append((float(h1), np.nanmean(sb), np.nanmin(sb), np.nanmax(sb), np.nanmean(sl)))
    return np.array(out)
HG0 = [fmt(x) for x in np.arange(0.05, 0.3501, 0.025)]; HG12 = [fmt(x) for x in np.arange(2.15, 2.3501, 0.025)]
CS0, CS12 = carrier(HG0, 0.0), carrier(HG12, 0.5)
c0 = fig.add_subplot(gB[0]); c1 = fig.add_subplot(gB[1], sharey=c0)
for y in (0.5,):
    for ax in (c0, c1): ax.axhline(y, color=GREY, ls='--', lw=1.5, zorder=0)
for y, lab in ():
    c0.text(0.066, y + 0.012, lab, fontsize=fs - 4, va='bottom', ha='left', color='dimgray')
for ax, cs in ((c0, CS0), (c1, CS12)):
    if len(cs) == 0: continue
    ax.plot(cs[:, 0], cs[:, 1], 'o-', color=CRIMSON, ms=7, lw=2.4, mec='k', mew=0.8, label=r'BP, $D = 256$')
    lc = cs[:, 0] > 0.12            # below h = 0.125J the magnetization is too close to the noise floor for the field derivative
    ax.plot(cs[lc, 0], cs[lc, 4], 's:', color='k', ms=6, lw=2.2, label='Loop corrected')
c0.set(xlim=(0.06, 0.34), ylim=(0.36, 0.7), ylabel=r'$s$'); c0.set_xticks([0.1, 0.2, 0.3]); c0.set_yticks([0.4, 0.5, 0.6, 0.7]); c0.set_xlabel(r'$h/J$', x=0.81)
c0.legend(loc='center', bbox_to_anchor=(0.6, 0.2), fontsize=fs - 4, handlelength=1.6, borderpad=0.3)
c0.set_title(r'$m_z = 0$', fontsize=fs - 2)
c1.set(xlim=(2.165, 2.335)); c1.set_xticks([2.2, 2.3]); plt.setp(c1.get_yticklabels(), visible=False)
c1.set_title(r'$m_z = \frac{1}{2}$', fontsize=fs - 2)
c0.text(0.83, 1.13, 'Carrier Spin', transform=c0.transAxes, ha='center', va='bottom', fontsize=fs + 2); label(c0, 'B', x=-0.25, y=1.13)
# ---------- C. entropy at T = 0.005J ----------
ax = fig.add_subplot(G[2])
for h1, h2 in [(0, 0.425), (1.8, 1.875), (2.2, 2.525)]: ax.axvspan(h1, h2, color='whitesmoke', lw=0, zorder=0)
top = ax.secondary_xaxis('top'); top.set_xticks([0.21, 1.84, 2.36]); top.set_xticklabels([r'$m_z\!=\!0$', r'$\frac{1}{3}$', r'$\frac{1}{2}$'], fontsize=fs - 4); top.tick_params(length=0, pad=2)
for y, lab, dy, ls in [(S0_BETHE, r'$\lambda_{\rm B}/3$', -0.004, '--'), (0.161533 / 3, r'$\lambda/3$', 0.004, ':'), (np.log(2) / 6, r'$\frac{1}{6}\ln 2$', 0.0, '--')]:
    ax.axhline(y, color=GREY, ls=ls, lw=1.5, zorder=1); ax.text(4.06, y + dy, lab, fontsize=fs - 3, ha='left', va='center', color='dimgray')
ent = []
for hh in sorted({'0.0', '1.83', '2.025', '2.25'} | {fmt(x) for x in np.arange(0.1, 4.001, 0.1)}, key=float):
    r = load256(hh)
    if r is not None: ent.append((float(hh), *entropy128(r, 0.005)))
ent = np.array(sorted(ent)); ok = np.isfinite(ent[:, 1])
ax.plot(ent[ok, 0], ent[ok, 1], 'o-', color=CRIMSON, ms=6, lw=2.4, mec='k', mew=0.6, label=r'BP, $D = 256$')
ax.plot(ent[ok, 0], ent[ok, 2], 's:', color='k', ms=5, lw=2.2, label='Loop corrected')
ax.set(xlim=(0, 4), ylim=(0, 0.175), xlabel=r'$h/J$', ylabel=r'$s$'); ax.set_xticks([0, 1, 2, 3, 4]); ax.set_yticks([0, 0.05, 0.1, 0.15])
ax.legend(loc='upper right', bbox_to_anchor=(0.985, 0.985), fontsize=fs - 4, handlelength=1.6, borderpad=0.3)
ax.set_title(r'Entropy Density, $T = 0.005J$', pad=38); label(ax, 'C', x=-0.13, y=1.13)
print('carrier m=0', np.round(CS0, 3).tolist()); print('carrier 1/2', np.round(CS12, 3).tolist()); print('entropy', np.round(ent, 4).tolist())
fig.savefig(PREVIEW + 'Fig4_stab_D256.pdf', bbox_inches='tight'); fig.savefig(PREVIEW + 'Fig4_stab_D256.png', dpi=60, bbox_inches='tight')
print('m=0 gaps', np.round(g0[:, :2], 3).tolist())
print('1/2: holes', dict(zip(H12[dn], np.round(G12[dn, 1], 3))), 'particles', dict(zip(H12[up], np.round(G12[up, 0], 3))))
