"""Entropy between the m_z = 0 and 1/3 plateaus vs counting models, all in the Bethe (BP) approximation on the
z = 3 honeycomb of triangles (BP gives exactly the Bethe dimer entropy lambda_B/3 at h = 0).
 (M)   monomer-dimer gas, monomer = unpaired triangle with S^z = +1/2: rho monomers per triangle, m_z = rho/3
 (M+c) the same with a free two-fold chirality per unpaired triangle: + rho ln 2
 (T)   dimer coverings, each pair a singlet or a polarized triplet (fraction t): m_z = t/3
Bethe monomer-dimer (fugacity x per monomer): cavity a = 1/(x + 2a), Z_v = x + 3a, Z_e = 1 + a^2,
f = ln Z_v - 3/2 ln Z_e, rho = x / Z_v, s = f - rho ln x (per triangle). x -> 0 gives lambda_B = 1/2 ln(4/3)."""
from astyle import *
def bethe_md(x):
    a = (-x + np.sqrt(x * x + 8)) / 4; Zv = x + 3 * a; Ze = 1 + a * a
    f = np.log(Zv) - 1.5 * np.log(Ze); rho = x / Zv
    return rho, f - rho * np.log(x)
xs = np.logspace(-6, 4, 4000); rho, sMD = bethe_md(xs)
assert abs(sMD[0] - 0.5 * np.log(4 / 3)) < 1e-4
H = lambda t: -(t * np.log(t) + (1 - t) * np.log(1 - t))
lamB = 0.5 * np.log(4 / 3)
m = np.linspace(1e-4, 1 / 3 - 1e-4, 400)
sM = np.interp(3 * m, rho, sMD) / 3; sMc = sM + m * np.log(2); sT = (lamB + 0.5 * H(3 * m)) / 3
hs, b, E, M, CV, S = load_heatmaps(); beta = b[1:]; M, S = M[1:], S[1:]
fig, ax = plt.subplots(figsize=(8, 5.6))
for B, c in zip((100, 200), rocket(2, 0.3, 0.65)):
    i = np.argmin(abs(beta - B)); sel = (hs >= 0.0) & (hs <= 1.9)
    ax.plot(M[i, sel], S[i, sel], 'o', ms=5, color=c, mec='k', mew=0.4, label=r'BP, $D = 96$, $T = %gJ$' % (1 / B))
ax.plot(m, sM, 'k-', lw=2.2, label='monomer-dimer (Bethe)'); ax.plot(m, sMc, 'k--', lw=2, label='+ chirality')
ax.plot(m, sT, color=GREY, ls=':', lw=2.5, label='singlet/triplet dimers (Bethe)')
ax.set(xlim=(0, 0.36), ylim=(0, 0.25), xlabel=r'$m_z$', ylabel=r'$s$'); ax.legend(fontsize=fs - 6, loc='upper right')
ax.set_title(r'Entropy between $m_z = 0$ and $\frac{1}{3}$')
fig.savefig('/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/monomer_dimer/md_vs_data.pdf'); fig.savefig(SCR + 'md_vs_data.png', dpi=60)
i = np.argmin(abs(beta - 200))
print(' h     m_z     s_BP(T=.005)  s_M     s_M+chir  s_T')
for h0 in (0.5, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.7):
    j = np.argmin(abs(hs - h0)); mm = M[i, j]
    print(f'{h0:4.2f}  {mm:.4f}  {S[i, j]:.4f}       {np.interp(mm, m, sM):.4f}  {np.interp(mm, m, sMc):.4f}    {np.interp(mm, m, sT):.4f}')
print('max Bethe monomer-dimer entropy per spin:', sMD.max() / 3, 'at m_z =', rho[np.argmax(sMD)] / 3)
