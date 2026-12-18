"""Fig. 1, all panels in one figure: A ruby lattice and two-site iTNS, B simplex liquid as a mixture of simplex crystals,
C entropy, D heat capacity, E simplex-pair RDM spectrum (C-E as in fig1cd.py)."""
import numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, FancyArrowPatch
from matplotlib.transforms import Affine2D
from ruby_data import *
OUT = FIGDIR
SCR = PREVIEW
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
gs = fig.add_gridspec(1, 5, width_ratios=[1.6, 2.7, 1.75, 1.75, 1.1], wspace=0.27, left=0.005, right=0.995, top=0.885, bottom=0.16)
def letter(ax, s, dx=-0.02): fig.text(ax.get_position().x0 + dx, 0.96, r'\textbf{%s.}' % s, fontsize=11.5, ha='left', va='center')

# ================= A: ruby lattice and two-site iTNS =================
def fade(ax, width=0.22, n=240):
    """White overlay whose opacity rises towards the edges of the axes: the drawing reads as a window on an infinite lattice."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    X, Y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n)); d = np.minimum(np.minimum(X, 1 - X), np.minimum(Y, 1 - Y)) / width
    t = np.clip(1 - d, 0, 1); img = np.ones((n, n, 4)); img[..., 3] = t * t * (3 - 2 * t)
    ax.imshow(img, extent=[x0, x1, y0, y1], zorder=20, interpolation='bicubic', aspect='equal'); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
pA, pB, pC = gs[0].get_position(fig), gs[1].get_position(fig), gs[2].get_position(fig)
xA, wA = 0.0, pB.x0 - 0.012; xB, wB = pB.x0 - 0.004, pC.x0 - 0.05 - (pB.x0 - 0.004)
ax = fig.add_axes([xA, 0.375, wA, 0.555]); ax.set_aspect('equal'); ax.axis('off')
pts, edges = honeycomb(6.2); nbr = {i: [] for i in range(len(pts))}
for i, j in edges: nbr[i].append(j); nbr[j].append(i)
ang = lambda i, j: np.degrees(np.arctan2(*(pts[j] - pts[i])[::-1]))
find = lambda p: int(np.argmin(np.hypot(*(pts - p).T)))
cell = {find(u(30)): ORANGE, find(u(330)): PURPLE}                              # one unit cell
for i, j in edges:
    seg(ax, pts[i], pts[j], color='#f8d9d9', lw=2.6, zorder=0)                # coarse-grained honeycomb underneath
    jh, jd = link_bonds(pts[i], pts[j])
    for p, q in jh + jd: seg(ax, p, q, color='k', lw=0.65, zorder=1)
for i in range(len(pts)):
    if len(nbr[i]) < 3: continue
    c = corners(pts[i], [ang(i, j) for j in nbr[i]]); ax.add_patch(Polygon(c, closed=True, fill=False, ec='k', lw=0.65, zorder=1))
    for sp in c: ax.add_patch(Circle(sp, 0.1, fc=cell.get(i, SITE), ec='k', lw=0.55, zorder=3))
# the three couplings, coloured on one triangle and one square
i1, i2 = find(u(90)), find(u(150)); jh, jd = link_bonds(pts[i1], pts[i2]); c1 = corners(pts[i1], [ang(i1, j) for j in nbr[i1]])
top = sorted(c1, key=lambda p: -p[1])[:2]
seg(ax, top[0], top[1], color='#c0392b', lw=1.9, zorder=2); seg(ax, *jh[1], color='#1f3a93', lw=1.9, zorder=2); seg(ax, *jd[0], color='#2e8b57', lw=1.9, zorder=2)
ax.set_xlim(-2.62, 2.62); ax.set_ylim(-2.42, 2.42); fade(ax, width=0.13)
fig.text(0.004, 0.96, r'\textbf{A.}', fontsize=11.5, ha='left', va='center')
kx = fig.add_axes([xA, 0.3, wA, 0.07]); kx.axis('off'); kx.set_xlim(0, 3); kx.set_ylim(0, 1)
for n, (lab, c) in enumerate(((r'$J_t$', '#c0392b'), (r'$J_h$', '#1f3a93'), (r'$J_d$', '#2e8b57'))):
    kx.plot([0.32 + n * 0.88, 0.62 + n * 0.88], [0.5, 0.5], color=c, lw=1.9, solid_capstyle='round'); kx.text(0.68 + n * 0.88, 0.5, lab, color=c, fontsize=9.5, va='center', ha='left')
# two-site iTNS
ax = fig.add_axes([xA, 0.0, wA, 0.28]); ax.set_aspect('equal'); ax.axis('off')
for x0, c, rot in ((-1.0, ORANGE, 90), (1.0, PURPLE, -90)):
    cen = np.array([x0, 0.0]); sg = np.sign(x0)
    for a2 in (60, -60): seg(ax, cen, cen + 1.05 * np.array([sg * np.cos(np.radians(60)), np.sin(np.radians(a2))]), color='k', lw=1.8, zorder=0)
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
def random_covering(pts, edges, nbr, rng, sweeps=40000):
    """A random dimer covering of the honeycomb patch: start from the Kekule covering (three dimers on every third
    hexagon) and apply random hexagon flips."""
    b1, b2 = np.sqrt(3) * u(0), np.sqrt(3) * u(60); mate = {}; hexes = []
    for m in range(-6, 7):
        for n in range(-6, 7):
            cx = m * b1 + n * b2
            ring = sorted([i for i in range(len(pts)) if abs(np.hypot(*(pts[i] - cx)) - 1) < 1e-5], key=lambda i: np.arctan2(*(pts[i] - cx)[::-1]))
            if len(ring) < 6: continue
            hexes.append(ring)
            if (m - n) % 3 == 0:
                for k in range(3): mate[ring[2 * k]] = ring[2 * k + 1]; mate[ring[2 * k + 1]] = ring[2 * k]
    for _ in range(sweeps):
        h = hexes[rng.integers(len(hexes))]
        if any(i not in mate for i in h): continue
        for o in (0, 1):
            if all(mate[h[(2 * k + o) % 6]] == h[(2 * k + o + 1) % 6] for k in range(3)):
                for k in range(3):
                    p, q = h[(2 * k + o + 1) % 6], h[(2 * k + o + 2) % 6]; mate[p] = q; mate[q] = p
                break
    return {tuple(sorted((i, j))) for i, j in mate.items()}
rng = np.random.default_rng(7)
fig.text(xB, 0.96, r'\textbf{B.}', fontsize=11.5, ha='left', va='center')
fig.text(xB + wB / 2, 0.925, r'Simplex liquid, $T \lesssim 10^{-2}J$', fontsize=10.5, ha='center', va='center')
fig.text(xB + wB / 2, 0.81, r'$\rho(T) \simeq \frac{1}{|\mathcal{D}|}\sum_{d \in \mathcal{D}} |\psi_d\rangle\langle\psi_d|$', fontsize=10.5, ha='center', va='center')
wwin = 0.235 * wB; hwin = wwin * 9.5 / 2.6; gap = (0.86 * wB - 3 * wwin) / 2; rows = (0.505, 0.265)
for n in range(5):                                                            # three coverings on the first line, two on the second
    row, colm = divmod(n, 3); x0w, y0w = xB + colm * (wwin + gap), rows[row]
    ax = fig.add_axes([x0w, y0w, wwin, hwin]); ax.set_aspect('equal'); ax.axis('off')
    mset = random_covering(pts, edges, nbr, rng)
    for i, j in edges:
        if (i, j) in mset: capsule(ax, pts[i], pts[j], 0.4, fc=PINK, ec='k', lw=0.5, zorder=1)
    for i, j in edges: seg(ax, pts[i], pts[j], color=NAVY if (i, j) in mset else '0.6', lw=1.6 if (i, j) in mset else 0.5, zorder=2)
    for p in pts: ax.add_patch(Circle(p, 0.19, fc=SITE, ec='k', lw=0.45, zorder=3))
    ax.set_xlim(-3.0, 3.0); ax.set_ylim(-3.0, 3.0); fade(ax, width=0.17)
    fig.text(x0w + wwin + gap / 2, y0w + hwin / 2, r'$+$' if n < 4 else r'$+\cdots$', fontsize=11, ha='center' if n < 4 else 'left', va='center') if n != 4 else \
        fig.text(x0w + wwin + 0.006, y0w + hwin / 2, r'$+\cdots$', fontsize=11, ha='left', va='center')
# zoom: one strongly paired pair of simplices and its weak bonds to the neighbours
ax2 = fig.add_axes([xB, 0.0, wB, 0.235]); ax2.set_aspect('equal'); ax2.axis('off')
qA, qB = np.array([-0.5, 0.0]), np.array([0.5, 0.0]); dA, dB = [0, 120, -120], [180, 60, -60]
capsule(ax2, qA, qB, 0.52, fc=PINK, ec='k', lw=0.7, zorder=0)
jh, jd = link_bonds(qA, qB)
for p, q in jh + jd: seg(ax2, p, q, color=NAVY, lw=1.7, zorder=2)
for p, dd in ((qA, dA), (qB, dB)):
    c = corners(p, dd); ax2.add_patch(Polygon(c, closed=True, fill=False, ec=NAVY, lw=1.7, zorder=2))
    for d in dd[1:]:                                                              # weak bonds to the two other neighbours
        jh2, jd2 = link_bonds(p, p + u(d))
        for p1, p2 in jh2: seg(ax2, p1, p1 + 0.95 * (p2 - p1), color=SKY, lw=1.2, ls=(0, (2.2, 1.4)), zorder=1)
        for p1, p2 in jd2: seg(ax2, p1, p1 + 0.62 * (p2 - p1), color=SKY, lw=1.2, ls=(0, (2.2, 1.4)), zorder=1)
    for sp in c: ax2.add_patch(Circle(sp, 0.105, fc=SITE, ec='k', lw=0.6, zorder=3))
ax2.plot([1.5, 1.95], [0.26, 0.26], color=NAVY, lw=1.7); ax2.text(2.1, 0.26, 'strongly paired', fontsize=9, va='center')
ax2.plot([1.5, 1.95], [-0.26, -0.26], color=SKY, lw=1.1, ls=(0, (2.2, 1.6))); ax2.text(2.1, -0.26, 'weak correlations', fontsize=9, va='center')
ax2.set_xlim(-2.0, 5.2); ax2.set_ylim(-0.9, 0.9)

IF = 8.8                      # one size for all inset and legend text
# ================= C: entropy density =================
def at(r, key, T):
    ok = np.isfinite(r[key]); return r[key][ok][np.argmin(abs(r['betas'][ok] - 1 / T))]
R256 = RESUB + '/'
def load_256():
    """D = 256 at h = 0: one cooling run (beta 0 -> 110, continued from its checkpoint with the BP messages to 206).
    The energy is measured on a non-uniform grid (d beta = 0.04 below beta = 10, 0.2 above), so C_v is differentiated on
    the actual grid. The loop correction s_LC = s + Delta - beta dDelta/dbeta is evaluated at the centre of the windows
    where the loop weight was sampled (beta = 106 and 200; quadratic fit of Delta(beta) over each window)."""
    fs = [np.load(R256 + 'clean256/Fresh_Chi256h0.0Beta%s_F32_2ndorder_fast.npz' % w) for w in ('0.0to110.0', '110.0to206.0')]
    b = np.concatenate([f['betas'] for f in fs]); e = np.concatenate([f['bp_es'] for f in fs])
    k = np.r_[True, np.diff(b) > 1e-9]; b, e = b[k], e[k]
    cv = -b ** 2 * np.gradient(e, b, edge_order=2); hi = b >= 10; cv[hi] = savgol_filter(cv[hi], 21, 2)
    s = np.log(2) + b * e - cumulative_trapezoid(e, b, initial=0)
    lc = {}
    for f, lo, hi_ in ((np.load(R256 + 'lcwin256/Fresh_Chi256h0.0Beta100.0to112.0_F32_2ndorder_fast.npz'), 100, 112), (fs[1], 194, 206)):
        bb, dl = f['betas'], f['delta_lc'] / 3; m = np.isfinite(dl) & (bb >= lo - 1e-9) & (bb <= hi_ + 1e-9)
        c = np.polyfit(bb[m], dl[m], 2); bc = 0.5 * (lo + hi_)
        lc[bc] = np.interp(bc, b, s) + np.polyval(c, bc) - bc * np.polyval(np.polyder(c), bc)
    return dict(betas=b, e=e, cv=cv, s=s, lc=lc)   # inset (T = 0.01J): s_BP(100) + the correction term from beta = 106
H0_DS = (64, 96, 128, 144, 196, 256)
def h0_series(D, B=100.0):
    """h = 0 series, one protocol for every D (step 0.005, Float64 readout): s_BP and s_LC at T = 0.01J; the loop
    correction Delta(beta) is fitted linearly over its window 94 <= beta <= 106."""
    d = np.load(RESUB + '/h0_consistent/dt0.005/Fresh_Chi%dh0.0Beta0.0to106.0_F32_2ndorder_fast.npz' % D); b, e = d['betas'], d['bp_es']
    s = np.interp(B, b, np.log(2) + b * e - cumulative_trapezoid(e, b, initial=0))
    dl = d['delta_lc'] / 3; m = np.isfinite(dl) & (b >= 94 - 1e-9); c = np.polyfit(b[m], dl[m], 1)
    return s, s + np.polyval(c, B) - B * c[0]
r256 = load_256()
runs = {64: load_run(64, '0.0', '200.0'), 96: load_run(96, '0.0', '200.0'), 128: load_run(128, '0.0', '200.0'), 144: load_run(144, '0.0', '100.0'), 196: load_196('0.0')}
ax = fig.add_subplot(gs[2]); r = runs[128]; T = 1 / r['betas'][1:]
ax.axhline(np.log(2), color=GREY, lw=1.3, ls='--'); ax.text(8, np.log(2) + 0.012, r'$\ln 2$', ha='right', va='bottom', fontsize=9)
ax.plot(T, r['s'][1:], color=CRIMSON, lw=1.6, label=r'BP')
ax.plot(T, r['s_lc'][1:], color='k', lw=1.5, ls=':', label='Loop corr.')
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), ylim=(0, 0.8), xlabel=r'Temperature $T/J$'); ax.set_yticks([0, 0.2, 0.4, 0.6]); ax.set_xticks([1e-2, 1e-1, 1, 10])
ax.set_title('Entropy Density'); ax.legend(loc='lower right', handlelength=1.6, borderpad=0.35, fontsize=IF)
ia = ax.inset_axes([0.06, 0.35, 0.56, 0.5]); Ds = np.array(sorted(runs))
for y, c, ls, lab, va, dy in ((S0_EXACT, GREY, '--', r'$\lambda/3$', 'bottom', 0.00008), (S0_LC1, 'k', ':', r'$\lambda_{\rm B}/3 + W_6$', 'bottom', 0.00008),
                              (S0_BETHE, CRIMSON, ':', r'$\lambda_{\rm B}/3$', 'bottom', 0.00008)):
    ia.axhline(y, color=c, lw=1.0, ls=ls); ia.text(22, y + dy, lab, color=c, fontsize=IF - 2.3, va=va, ha='left')
h0 = [h0_series(D) for D in H0_DS]
ia.plot(H0_DS, [x[0] for x in h0], 'o-', color=CRIMSON, ms=3.6, lw=1.1, mec='k', mew=0.4)
ia.plot(H0_DS, [x[1] for x in h0], 's:', color='k', ms=3.4, lw=1.1)
ia.set_xlim(16, 270); ia.set_ylim(0.0315, 0.0572); ia.set_xticks([64, 256])
ia.set_yticks([]); ia.tick_params(labelsize=IF, length=2.5, width=0.8, pad=2); ia.set_xlabel(r'$D$', fontsize=IF, labelpad=-8.5)
for sp in ia.spines.values(): sp.set_linewidth(1.0)
letter(ax, 'C', dx=-0.03)

# ================= D: heat capacity =================
ax = fig.add_subplot(gs[3])
cruns = {16: ('100.0', 'ComputedLogZ'), 64: ('200.0', 'V2'), 128: ('200.0', 'V2'), 256: None}
cols = dict(zip(cruns, [sns.color_palette('rocket', as_cmap=True)(x) for x in np.linspace(0.05, 0.7, 4)]))
for D, (bm, kind) in ((D, v or (None, None)) for D, v in cruns.items()):
    r = r256 if D == 256 else load_run(D, '0.0', bm, kind=kind); T = 1 / r['betas'][1:]; ax.plot(T, r['cv'][1:], color=cols[D], lw=1.5, label=r'$%d$' % D)
ax.set_xscale('log'); ax.set(xlim=(5e-3, 10), ylim=(-0.01, 0.65), xlabel=r'Temperature $T/J$'); ax.set_yticks([0, 0.2, 0.4, 0.6]); ax.set_xticks([1e-2, 1e-1, 1, 10]); ax.set_title('Heat Capacity')
ax.legend(loc='upper left', title=r'$D$', title_fontsize=IF, handlelength=0.8, borderpad=0.25, labelspacing=0.12, fontsize=IF, handletextpad=0.35, borderaxespad=0.25)
r = r256; b = r['betas']; m = (b > 20) & (b < 40)
p = np.polyfit(b[m], np.log(r['cv'][m] / b[m] ** 2), 1); gap = -p[0]
ax.fill_between([1 / 40, 1 / 20], -0.01, 0.27, color='whitesmoke', zorder=0)
ia = ax.inset_axes([0.41, 0.47, 0.56, 0.5]); ia.set_facecolor('whitesmoke')
ia.semilogy(b[m], r['cv'][m] / b[m] ** 2, color=cols[256], lw=1.6); ia.semilogy(b[m], np.exp(np.polyval(p, b[m])), 'k--', lw=1.0)
ia.text(0.5, 0.06, r'$\Delta_s\!=\!%.2fJ$' % gap, transform=ia.transAxes, ha='center', va='bottom', fontsize=IF)
ia.set_xlim(19, 41); ia.set_xticks([20, 40]); ia.tick_params(labelsize=IF, length=2.5, width=0.8, which='both', pad=2); ia.minorticks_off()
yy = r['cv'][m] / b[m] ** 2; ia.set_ylim(yy.min() / 5.5, yy.max() * 1.6); ia.set_yticks([]); ia.minorticks_off(); ia.tick_params(axis='y', which='both', left=False, right=False)
ia.text(0.96, 0.93, r'$\log (C_v/\beta^2)$', transform=ia.transAxes, ha='right', va='top', fontsize=IF)
ia.set_xlabel(r'$\beta J$', fontsize=IF, labelpad=-8.5)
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
ax.legend(loc='center right', bbox_to_anchor=(1, 0.6), title=r'$\langle \mathbf{S}_a\cdot\mathbf{S}_b\rangle$', fontsize=IF, title_fontsize=IF, handletextpad=0.2, labelspacing=0.3, borderpad=0.35)
letter(ax, 'E', dx=-0.045)
fig.savefig(OUT + 'Fig1_v5.pdf'); fig.savefig(SCR + 'Fig1_v5.png', dpi=170)
print('gap', gap)
