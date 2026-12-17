"""m_z = 1/2 plateau pinned C6 -> C3 test (h = 2.25J): O = m_A - m_B with field h +- eps on the up / down triangles.
Free manifold: O depends on eps/T only and T chi_O saturates; an ordering tendency gives chi_O ~ 1/(T - theta) and
growth of the eps = 0 asymmetry. Outputs to ceph/Data/Ruby/Resubmission/pin12."""
from astyle import *
import os
P = '/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/pin12'
EPS = [0.005, 0.01, 0.02]
def load(D, eps):
    f = f'{P}/Pin12_Chi{D}h2.25eps{eps}.npz'
    if not os.path.exists(f): return None
    d = np.load(f); return d['betas'], d['mA'] - d['mB'], d['bp_es']
Ds = [D for D in (64, 96) if load(D, 0.0) is not None]
EC = dict(zip(EPS, rocket(3, 0.25, 0.7)))
fig, axs = plt.subplots(1, 3, figsize=(21, 5.4), gridspec_kw=dict(wspace=0.32))
print(' D    eps    beta_max   T*chi_O at T = 0.1, 0.05, 0.02, 0.01, 0.005      eps/T at O = O_max/2')
for D, ls in zip(Ds, ('--', '-')):
    b0, o0, _ = load(D, 0.0)
    axs[2].plot(1 / b0, np.abs(o0), color='k', ls=ls, label=r'$\epsilon = 0$, $D = %d$' % D)
    for eps in EPS:
        r = load(D, eps)
        if r is None: continue
        b, o, e = r; o = o - np.interp(b, b0, o0); T = 1 / b
        axs[0].plot(T, T * o / eps, color=EC[eps], ls=ls, label=r'$\epsilon = %g$' % eps if D == Ds[-1] else None)
        axs[1].plot(eps / T, o, color=EC[eps], ls=ls)
        row = ['%+.4f' % (Tt * np.interp(1 / Tt, b, o) / eps) if b[-1] >= 1 / Tt else '   --  ' for Tt in (0.1, 0.05, 0.02, 0.01, 0.005)]
        half = np.max(o) / 2; k = np.argmax(o >= half)
        print(f' {D:3d}  {eps:.3f}  {b[-1]:7.1f}   ' + '  '.join(row) + f'      {eps * b[k]:.3f}')
axs[0].set_xscale('log'); axs[0].set(xlim=(5e-3, 1), xlabel=r'Temperature $T/J$', ylabel=r'$T\chi_O$'); axs[0].legend(fontsize=fs - 5); axs[0].set_title(r'Curie Constant, $O = m_A - m_B$'); label(axs[0], 'A')
axs[1].set_xscale('log'); axs[1].set(xlabel=r'$\epsilon/T$', ylabel=r'$O$'); axs[1].set_title(r'Collapse in $\epsilon/T$'); label(axs[1], 'B')
axs[2].set_xscale('log'); axs[2].set_yscale('log'); axs[2].set(xlim=(5e-3, 1), xlabel=r'Temperature $T/J$', ylabel=r'$|O|$'); axs[2].legend(fontsize=fs - 5); axs[2].set_title(r'Unpinned Asymmetry'); label(axs[2], 'C')
fig.savefig(P + '/pin12_pilot.pdf'); fig.savefig(SCR + 'pin12_pilot.png', dpi=60)
for D in Ds:
    b0, o0, _ = load(D, 0.0)
    print(f' D={D} eps=0: |O| at T=0.05, 0.02, 0.01, 0.005:', ['%.2e' % abs(np.interp(B, b0, o0)) if b0[-1] >= B else '--' for B in (20, 50, 100, 200)])
