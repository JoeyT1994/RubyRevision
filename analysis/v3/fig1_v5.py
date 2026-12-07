"""Fig. 1, all panels in one figure: A ruby lattice and two-site iTNS, B simplex liquid as a mixture of simplex crystals,
C entropy, D heat capacity, E simplex-pair RDM spectrum (C-E as in fig1cd.py)."""
import sys; sys.path.insert(0, '/mnt/home/jtindall/Documents/Ruby/analysis')
import numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, FancyArrowPatch
from matplotlib.transforms import Affine2D
from ruby_data import *
OUT = '/mnt/home/jtindall/Documents/Ruby/FiniteT_Ruby_Lattice/resub/Figures/'
SCR = '/tmp/claude-2043/-mnt-home-jtindall-Documents-Ruby/d851243a-3588-4a97-9d36-1fc35050bc84/scratchpad/'
CRIMSON, MINT, LAV, BLUE, GREY = '#a82e5f', '#91e1c6', '#9a7fdc', '#324ab9', '#808080'
ORANGE, PURPLE, SITE, PINK, NAVY, SKY = '#e8a317', '#c79bd8', '#cfcfcf', '#f6c9c9', '#1d2a6b', '#7fcdea'
mpl.rcParams.update({
    'text.usetex': True, 'font.family': 'serif', 'text.latex.preamble': r'\usepackage{amsmath,amssymb}',
    'font.size': 10, 'axes.labelsize': 10.5, 'axes.titlesize': 10.5, 'legend.fontsize': 8, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'axes.linewidth': 1.3, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0, 'xtick.major.size': 4, 'ytick.major.size': 4,
    'xtick.minor.size': 2, 'ytick.minor.size': 2, 'legend.frameon': True, 'legend.fancybox': True, 'legend.framealpha': 1,
    'legend.edgecolor': '#cccccc', 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42})
u = lambda deg: np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
RT = 1 / (1 + np.sqrt(3))                      # triangle circumradius for a regular ruby lattice (honeycomb bond = 1)

# ---------------- geometry ----------------
def honeycomb(rmax):
    """Vertices and edges of the honeycomb (bond length 1) within rmax of a hexagon centre at the origin."""
    b1, b2 = np.sqrt(3) * u(0), np.sqrt(3) * u(60); pts = []
    for m in range(-4, 5):
        for n in range(-4, 5):
            for k in range(6):
                p = m * b1 + n * b2 + u(30 + 60 * k)
                if np.hypot(*p) <= rmax and not any(np.hypot(*(p - q)) < 1e-6 for q in pts): pts.append(p)
    pts = np.array(pts)
    edges = [(i, j) for i in range(len(pts)) for j in range(i + 1, len(pts)) if abs(np.hypot(*(pts[i] - pts[j])) - 1) < 1e-6]
    return pts, edges
def matchings(n, edges):
    """All perfect matchings (dimer coverings) of a small graph."""
    nb = {i: [] for i in range(n)}
    for i, j in edges: nb[i].append(j); nb[j].append(i)
    out = []
    def rec(used, cur):
        free = [i for i in range(n) if i not in used]
        if not free: out.append(list(cur)); return
        i = free[0]
        for j in nb[i]:
            if j not in used: rec(used | {i, j}, cur + [(i, j)])
    rec(frozenset(), []); return out
def corners(p, dirs):
    """Spins of the triangle at honeycomb vertex p whose neighbours lie along dirs (degrees): corners between them."""
    return [p + RT * u(d + 60) for d in dirs]
def link_bonds(p, q):
    """The J_h (parallel) and J_d (diagonal) bonds of the square between the triangles at p and q."""
    d = np.degrees(np.arctan2(*(q - p)[::-1]))
    a1, a2 = p + RT * u(d + 60), p + RT * u(d - 60); b1, b2 = q + RT * u(d + 120), q + RT * u(d - 120)
    return [(a1, b1), (a2, b2)], [(a1, b2), (a2, b1)]
def capsule(ax, p, q, w, **kw):
    d = q - p; L = np.hypot(*d); ang = np.degrees(np.arctan2(d[1], d[0]))
    box = FancyBboxPatch((-w, -w), L + 2 * w, 2 * w, boxstyle=f'round,pad=0,rounding_size={w}', **kw)
    box.set_transform(Affine2D().rotate_deg(ang).translate(*p) + ax.transData); ax.add_patch(box)
def seg(ax, a, b, **kw): ax.plot([a[0], b[0]], [a[1], b[1]], solid_capstyle='round', **kw)

fig = plt.figure(figsize=(9.5, 2.6))
gs = fig.add_gridspec(1, 5, width_ratios=[1.5, 2.45, 1.8, 1.8, 1.4], wspace=0.36, left=0.005, right=0.995, top=0.885, bottom=0.16)
def letter(ax, s, dx=-0.02): fig.text(ax.get_position().x0 + dx, 0.96, r'\textbf{%s.}' % s, fontsize=11.5, ha='left', va='center')

# ================= A: ruby lattice and two-site iTNS =================
pA, pB, pC = gs[0].get_position(fig), gs[1].get_position(fig), gs[2].get_position(fig)
xA, wA = 0.0, pB.x0 - 0.012; xB, wB = pB.x0 - 0.004, pC.x0 - 0.05 - (pB.x0 - 0.004)
ax = fig.add_axes([xA, 0.3, wA, 0.63]); ax.set_aspect('equal'); ax.axis('off')
ring = [u(30 + 60 * k) for k in range(6)]                                    # the six triangles around a hexagon
dirs = [[30 + 60 * k, 30 + 60 * k + 120, 30 + 60 * k - 120] for k in range(6)]
col = {0: ORANGE, 5: PURPLE}                                                # one unit cell
for k in range(6):                                                          # coarse-grained honeycomb underneath
    seg(ax, ring[k], ring[(k + 1) % 6], color='#f8d9d9', lw=3.2, zorder=0); seg(ax, ring[k], ring[k] + 0.62 * u(30 + 60 * k), color='#f8d9d9', lw=3.2, zorder=0)
for k in range(6):
    p, q = ring[k], ring[(k + 1) % 6]; jh, jd = link_bonds(p, q)
    for a, b in jh + jd: seg(ax, a, b, color='k', lw=0.8, zorder=1)
    out = p + u(30 + 60 * k); jh, jd = link_bonds(p, out)                   # stubs towards the neighbours outside the ring
    for a, b in jh: seg(ax, a, a + 0.42 * (b - a), color='k', lw=0.8, zorder=1)
    for a, b in jd: seg(ax, a, a + 0.3 * (b - a), color='k', lw=0.8, zorder=1)
    c = corners(p, dirs[k]); ax.add_patch(Polygon(c, closed=True, fill=False, ec='k', lw=0.8, zorder=1))
    for s in c: ax.add_patch(Circle(s, 0.105, fc=col.get(k, SITE), ec='k', lw=0.7, zorder=3))
# couplings on the square between triangles 1 and 2, and a triangle edge
p, q = ring[1], ring[2]; jh, jd = link_bonds(p, q); c1 = corners(p, dirs[1])
seg(ax, c1[0], c1[2], color='#c0392b', lw=1.7, zorder=2); seg(ax, *jh[1], color='#1f3a93', lw=1.7, zorder=2); seg(ax, *jd[0], color='#2e8b57', lw=1.7, zorder=2)
ax.text(*(p + 0.045 * u(90)), r'$J_t$', color='#c0392b', fontsize=7.5, ha='center', va='center', zorder=4)
ax.text(*((jh[1][0] + jh[1][1]) / 2 + 0.26 * u(120)), r'$J_h$', color='#1f3a93', fontsize=9, ha='center', va='center')
ax.text(*((jd[0][0] + jd[0][1]) / 2 + 0.3 * u(-60)), r'$J_d$', color='#2e8b57', fontsize=9, ha='center', va='center', zorder=4)
ax.set_xlim(-1.72, 1.72); ax.set_ylim(-1.62, 1.75)
fig.text(0.004, 0.96, r'\textbf{A.}', fontsize=11.5, ha='left', va='center')
# two-site iTNS
ax = fig.add_axes([xA, 0.0, wA, 0.29]); ax.set_aspect('equal'); ax.axis('off')
for x0, c, rot in ((-1.0, ORANGE, 90), (1.0, PURPLE, -90)):
    cen = np.array([x0, 0.0]); s = np.sign(x0)
    for ang in (120, -120): seg(ax, cen, cen + 1.05 * u(90 - s * 90 + ang * s) if False else cen + 1.05 * np.array([s * np.cos(np.radians(60)), np.sin(np.radians(ang / 2))]), color='k', lw=1.8, zorder=0)
    for dx in (-0.22, 0.0, 0.22):
        seg(ax, cen + [dx, 0.5], cen + [1.4 * dx, 0.98], color='0.35', lw=0.8, ls=(0, (2, 1.5)), zorder=0); seg(ax, cen + [dx, -0.5], cen + [1.4 * dx, -0.98], color='0.35', lw=0.8, ls=(0, (2, 1.5)), zorder=0)
    ax.add_patch(Circle(cen, 0.62, fc='#c9ccdb', ec='k', lw=1.0, zorder=1))
    tri = [cen + 0.3 * u(rot + 120 * k) for k in range(3)]
    ax.add_patch(Polygon(tri, closed=True, fill=False, ec='k', lw=0.8, zorder=2))
    for t in tri: ax.add_patch(Circle(t, 0.115, fc=c, ec='k', lw=0.7, zorder=3))
seg(ax, [-0.38, 0], [0.38, 0], color='k', lw=1.8, zorder=0)
ax.text(0, 0.2, r'$D$', fontsize=10, ha='center', va='bottom')
ax.set_xlim(-2.4, 2.4); ax.set_ylim(-1.02, 1.02)

# ================= B: simplex liquid = mixture of simplex crystals =================
ax = fig.add_axes([xB, 0.3, wB, 0.44]); ax.set_aspect('equal'); ax.axis('off')
pts, edges = honeycomb(2.7); ms = matchings(len(pts), edges)
key = lambda m: tuple(sorted(tuple(sorted(e)) for e in m)); ms = sorted(ms, key=key)
pick = [ms[0], ms[len(ms) // 2], ms[-1]]
W = 7.4
for n, m in enumerate(pick):
    off = np.array([n * W, 0.0]); mset = {tuple(sorted(e)) for e in m}
    for i, j in edges:
        if (i, j) in mset: capsule(ax, pts[i] + off, pts[j] + off, 0.42, fc=PINK, ec='k', lw=0.6, zorder=1)
    for i, j in edges: seg(ax, pts[i] + off, pts[j] + off, color=NAVY if (i, j) in mset else '0.55', lw=1.8 if (i, j) in mset else 0.6, zorder=2)
    for p in pts: ax.add_patch(Circle(p + off, 0.2, fc=SITE, ec='k', lw=0.5, zorder=3))
    if n < 2: ax.text(off[0] + W / 2, 0, r'$+$', fontsize=11, ha='center', va='center')
ax.text(2 * W + 3.9, 0, r'$+\cdots$', fontsize=11, ha='left', va='center')
ax.set_xlim(-3.4, 2 * W + 6.3); ax.set_ylim(-3.25, 3.25)
fig.text(xB + wB / 2, 0.925, r'Simplex liquid, $T \ll \Delta_s$', fontsize=10.5, ha='center', va='center')
fig.text(xB + wB / 2, 0.81, r'$\rho(T) \simeq \frac{1}{|\mathcal{D}|}\sum_{d \in \mathcal{D}} |\psi_d\rangle\langle\psi_d|$', fontsize=10.5, ha='center', va='center')
fig.text(xB, 0.96, r'\textbf{B.}', fontsize=11.5, ha='left', va='center')
zoom_src = pts[list(pick[0][3])].mean(0)                                        # a pair in the first covering, zoomed below
# zoom: one strongly paired pair of simplices and its weak bonds to the neighbours
ax2 = fig.add_axes([xB, 0.01, wB, 0.27]); ax2.set_aspect('equal'); ax2.axis('off')
pA, pB = np.array([-0.5, 0.0]), np.array([0.5, 0.0]); dA, dB = [0, 120, -120], [180, 60, -60]
capsule(ax2, pA + 0.0 * u(0), pB, 0.52, fc=PINK, ec='k', lw=0.7, zorder=0)
jh, jd = link_bonds(pA, pB)
for a, b in jh + jd: seg(ax2, a, b, color=NAVY, lw=1.7, zorder=2)
for p, dd in ((pA, dA), (pB, dB)):
    c = corners(p, dd); ax2.add_patch(Polygon(c, closed=True, fill=False, ec=NAVY, lw=1.7, zorder=2))
    for d in dd[1:]:                                                              # weak bonds to the two other neighbours
        jh2, jd2 = link_bonds(p, p + u(d))
        for a, b in jh2: seg(ax2, a, a + 0.95 * (b - a), color=SKY, lw=1.2, ls=(0, (2.2, 1.4)), zorder=1)
        for a, b in jd2: seg(ax2, a, a + 0.62 * (b - a), color=SKY, lw=1.2, ls=(0, (2.2, 1.4)), zorder=1)
    for s in c: ax2.add_patch(Circle(s, 0.105, fc=SITE, ec='k', lw=0.6, zorder=3))
ax2.plot([1.5, 1.95], [0.26, 0.26], color=NAVY, lw=1.7); ax2.text(2.1, 0.26, 'strongly paired', fontsize=9, va='center')
ax2.plot([1.5, 1.95], [-0.26, -0.26], color=SKY, lw=1.1, ls=(0, (2.2, 1.6))); ax2.text(2.1, -0.26, 'weak correlations', fontsize=9, va='center')
ax2.set_xlim(-2.0, 5.2); ax2.set_ylim(-0.9, 0.9)

# ================= C: entropy density =================
def at(r, key, T):
    ok = np.isfinite(r[key]); return r[key][ok][np.argmin(abs(r['betas'][ok] - 1 / T))]
runs = {96: load_run(96, '0.0', '200.0'), 128: load_run(128, '0.0', '200.0'), 144: load_run(144, '0.0', '100.0'), 196: load_196('0.0')}
ax = fig.add_subplot(gs[2]); r = runs[128]; T = 1 / r['betas'][1:]
ax.axhline(np.log(2), color=GREY, lw=1.3, ls='--'); ax.text(8, np.log(2) + 0.012, r'$\ln 2$', ha='right', va='bottom', fontsize=9)
ax.plot(T, r['s'][1:], color=CRIMSON, lw=1.6, label=r'BP'); ax.plot(T, r['s_lc'][1:], color='k', lw=1.5, ls=':', label='Loop corr.')
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), ylim=(0, 0.8), xlabel=r'Temperature $T/J$'); ax.set_yticks([0, 0.2, 0.4, 0.6]); ax.set_xticks([1e-2, 1e-1, 1, 10])
ax.set_title('Entropy Density'); ax.legend(loc='lower right', handlelength=1.6, borderpad=0.35)
ia = ax.inset_axes([0.07, 0.36, 0.5, 0.47]); Ds = np.array(sorted(runs))
for y, c, ls, lab, va, dy in ((S0_EXACT, GREY, '--', r'$\lambda/3$', 'bottom', 0.0003), (S0_LC1, 'k', ':', r'$\lambda_{\rm B}/3 + W_6$', 'bottom', 0.0003),
                              (S0_BETHE, CRIMSON, ':', r'$\lambda_{\rm B}/3$', 'top', -0.0004)):
    ia.axhline(y, color=c, lw=1.0, ls=ls); ia.text(0.0003, y + dy, lab, color=c, fontsize=7.6, va=va, ha='left')
ia.plot(1 / Ds, [at(runs[D], 's', 0.01) for D in Ds], 'o-', color=CRIMSON, ms=3.2, lw=1.0, mec='k', mew=0.4)
ia.plot(1 / Ds, [at(runs[D], 's_lc', 0.01) for D in Ds], 's:', color='k', ms=3.0, lw=1.0)
ia.set_xlim(0, 0.0112); ia.set_ylim(0.0405, 0.0575); ia.set_xticks([0, 1 / 96]); ia.set_xticklabels([r'$0$', r'$1/96$'])
ia.set_yticks([]); ia.tick_params(labelsize=7.6, length=2.5, width=0.8); ia.set_xlabel(r'$1/D$', fontsize=8, labelpad=-7)
for sp in ia.spines.values(): sp.set_linewidth(1.0)
letter(ax, 'C', dx=-0.03)

# ================= D: heat capacity =================
ax = fig.add_subplot(gs[3])
cruns = {16: ('100.0', 'ComputedLogZ'), 64: ('200.0', 'V2'), 96: ('200.0', 'V2'), 196: ('100.0', 'CorrLength')}
cols = dict(zip(cruns, [sns.color_palette('rocket', as_cmap=True)(x) for x in np.linspace(0.05, 0.7, 4)]))
for D, (bm, kind) in cruns.items():
    r = load_run(D, '0.0', bm, kind=kind); T = 1 / r['betas'][1:]; ax.plot(T, r['cv'][1:], color=cols[D], lw=1.5, label=r'$D = %d$' % D)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), ylim=(-0.01, 0.65), xlabel=r'Temperature $T/J$'); ax.set_yticks([0, 0.2, 0.4, 0.6]); ax.set_xticks([1e-2, 1e-1, 1, 10]); ax.set_title('Heat Capacity')
ax.legend(loc='upper left', handlelength=0.7, borderpad=0.22, labelspacing=0.1, fontsize=6.8, handletextpad=0.3, borderaxespad=0.25)
r = load_run(196, '0.0', '100.0', kind='CorrLength'); b = r['betas']; m = (b > 20) & (b < 40)
p = np.polyfit(b[m], np.log(r['cv'][m] / b[m] ** 2), 1); gap = -p[0]
ax.fill_between([1 / 40, 1 / 20], -0.01, 0.27, color='whitesmoke', zorder=0)
ia = ax.inset_axes([0.47, 0.6, 0.4, 0.36]); ia.set_facecolor('whitesmoke'); ia.yaxis.tick_right(); ia.yaxis.set_label_position('right')
ia.semilogy(b[m], r['cv'][m] / b[m] ** 2, color=cols[196], lw=1.5); ia.semilogy(b[m], np.exp(np.polyval(p, b[m])), 'k--', lw=0.9)
ax.text(0.17, 0.3, r'$\Delta_s = %.2fJ$' % gap, fontsize=8, ha='left', va='bottom')
ia.set_xlim(19, 41); ia.set_xticks([20, 40]); ia.tick_params(labelsize=7.6, length=2.5, width=0.8, which='both'); ia.minorticks_off()
ia.set_xlabel(r'$\beta J$', fontsize=8, labelpad=-8); ia.set_ylabel(r'$C_v/\beta^2$', fontsize=8, labelpad=1)
for sp in ia.spines.values(): sp.set_linewidth(1.0)
letter(ax, 'D', dx=-0.03)

# ================= E: eigenvalues of the reduced density matrix of a simplex pair, T = 0.005J =================
eigs = np.flip(np.array([5.2666986803735555e-5, 5.272127382874651e-5, 5.274591965505871e-5, 5.275750667342314e-5, 5.2763245391173543e-5, 5.2773199476370234e-5, 5.2775985222046356e-5, 0.00010372420486649065, 0.00010381630837348057, 0.00010393131289699781, 0.00010395234696060239, 0.00010399396375674014, 0.00024257156645453832, 0.00024272686711979287, 0.0002427534986536865, 0.0004985676317275169, 0.000518664658297339, 0.0005187201668062209, 0.0005187452140080748, 0.0005188262453719685, 0.0005188595696794071, 0.0009879517196742208, 0.000988119875838141, 0.0009885018029721848, 0.000988637643314726, 0.0009888007143360046, 0.002367679410924416, 0.0023680726331359965, 0.0023682732236806527, 0.00257438786778628, 0.0025747135883266814, 0.0025748553867710883, 0.002577283681899025, 0.002577623373166826, 0.0025777708087634846, 0.002825885991793467, 0.0028260009637395608, 0.002826684410741435, 0.002826812982145377, 0.002828323633038143, 0.0028284840268011117, 0.0028297885167612308, 0.0028298759563574897, 0.0028308194184218857, 0.0028308222999833426, 0.004506124591510983, 0.0045066809299551275, 0.00450763045042207, 0.009923405935377015, 0.009924292787199711, 0.009926106365938934, 0.024209781940359193, 0.024213937035854324, 0.0286024241119434, 0.02860269882845034, 0.02860371483888514, 0.028605320641889285, 0.028606033241342674, 0.02860812105748642, 0.08484673931879516, 0.08484756453821304, 0.08484946250869617, 0.08668106288090285, 0.3349336703943823]))
n = np.arange(1, len(eigs) + 1)
cls = [(np.r_[0], '*', 9, MINT, r'$-0.381$'), (np.r_[13:16], 's', 4.5, LAV, r'$-0.147$'), (np.r_[16:19], '^', 5, BLUE, r'$-0.285$'), (np.r_[1:13, 19:24], 'o', 4.5, CRIMSON, r'$0$')]
ax = fig.add_subplot(gs[4])
ax.axhline(1/3, color=GREY, lw=1.0, ls=':', zorder=0); ax.axhline(1/12, color=GREY, lw=1.0, ls=':', zorder=0)
for idx, mk, msz, c, lab in cls: ax.plot(n[idx], eigs[idx], mk, ms=msz, color=c, mec='k', mew=0.5, ls='none', label=lab)
ax.set(xlim=(0, 24.5), ylim=(-0.015, 0.36)); ax.set_xticks([1, 7, 13, 19]); ax.set_yticks([0, 1/12, 1/3]); ax.set_yticklabels([r'$0$', r'$\frac{1}{12}$', r'$\frac{1}{3}$'])
ax.set_ylabel(r'$\lambda_i$', labelpad=1); ax.set_xlabel(r'$i$', labelpad=1); ax.set_title('Simplex Pair RDM')
ax.legend(loc='center right', bbox_to_anchor=(1, 0.6), title=r'$\langle \mathbf{S}_a\cdot\mathbf{S}_b\rangle$', fontsize=7.5, title_fontsize=8, handletextpad=0.2, labelspacing=0.35, borderpad=0.35)
letter(ax, 'E', dx=-0.045)
fig.savefig(OUT + 'Fig1_v5.pdf'); fig.savefig(SCR + 'Fig1_v5.png', dpi=170)
print('dimer coverings of the flake:', len(ms), ' gap', gap)
