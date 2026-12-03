"""SM figure: m_z = 1/2 plateau (h = 2.25J) pinned C6 -> C3 test, field h +- eps on the up / down triangles, O = m_A - m_B."""
from astyle import *
P = '/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/pin12'; EPS = [0.005, 0.01, 0.02]
EC = dict(zip(EPS, rocket(3, 0.25, 0.7)))
def load(D, eps):
    d = np.load(f'{P}/Pin12_Chi{D}h2.25eps{eps}.npz'); return d['betas'], d['mA'] - d['mB']
def Opin(D, eps):
    b, o = load(D, eps); b0, o0 = load(D, 0.0); return b, o - np.interp(b, b0, o0)
fig, axs = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw=dict(wspace=0.3))
for D, ls in ((64, '--'), (96, '-')):
    for eps in EPS:
        b, o = Opin(D, eps); axs[0].plot(1 / b, o / eps / b, color=EC[eps], ls=ls, lw=2.5, label=r'$\epsilon = %g$' % eps if D == 96 else None)
    b0, o0 = load(D, 0.0); axs[1].plot(1 / b0, np.abs(o0), color='k', ls=ls, lw=2.2, label=r'$D = %d$' % D)
axs[0].axhline(1, color='k', ls=':', lw=2, label=r'$T \to \infty$')
axs[0].plot([], [], color='gray', ls='--', lw=2.5, label=r'$D = 64$'); axs[0].plot([], [], color='gray', lw=2.5, label=r'$D = 96$')
axs[0].set_xscale('log'); axs[0].set(xlim=(5e-3, 1), ylim=(0, 1.1), xlabel=r'Temperature $T/J$', ylabel=r'$T\chi_O$')
axs[0].legend(loc='lower right', fontsize=fs - 5, ncol=2, columnspacing=0.8); axs[0].set_title('Pinned Susceptibility'); label(axs[0], 'A')
axs[1].set_xscale('log'); axs[1].set_yscale('log'); axs[1].set(xlim=(5e-3, 1), ylim=(1e-8, 1e-3), xlabel=r'Temperature $T/J$', ylabel=r'$|O|$, $\epsilon = 0$')
axs[1].legend(loc='upper right', fontsize=fs - 5); axs[1].set_title('Unpinned Asymmetry'); label(axs[1], 'B')
save(fig, 'S_pin12')
# Curie-Weiss fits, 1/chi_O = (T - theta)/C, eps = 0.005
for D in (64, 96):
    b, o = Opin(D, 0.005); T = 1 / b; ic = 0.005 / o
    for lo, hi in ((0.02, 0.2), (0.005, 0.01)):
        m = (T >= lo) & (T <= hi); p = np.polyfit(T[m], ic[m], 1); print(f'D={D} {lo}-{hi}: theta = {-p[1] / p[0]:+.4f} J, C = {1 / p[0]:.3f}')
    print(f'D={D} chi_O(T=0.005) = {np.interp(200, b, o) / 0.005:.1f}, O(eps=0.005) = {np.interp(200, b, o):.3f}')
