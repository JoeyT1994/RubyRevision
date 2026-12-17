"""SM figure: thermal depletion of the magnetization within the plateaus (D = 96), and the two-exponential fit
m_z - 1/2 = A_+ e^{-beta Delta_+} - A_- e^{-beta Delta_-} in the middle of the m_z = 1/2 plateau."""
import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig3.py')).read().split("C0, C12 = ")[0])
fig, axs = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw=dict(wspace=0.3))
ax = axs[0]; cs = rocket(4, 0.2, 0.75)
for (h0, mp), c in zip([(0.1, 0), (0.3, 0), (2.25, 0.5), (2.45, 0.5)], cs):
    j = np.argmin(abs(hs - h0)); ax.semilogy(beta, np.abs(M[:, j] - mp), color=c, label=r'$h = %gJ$' % h0)
ax.fill_between([0, 200], 1e-9, 1e-6, color='whitesmoke', zorder=0); ax.text(4, 2e-8, r'noise floor', ha='left', fontsize=fs - 4, color='gray')
ax.set(xlim=(0, 150), ylim=(1e-8, 0.3), xlabel=r'$\beta J$', ylabel=r'$|m_z - m_{\rm p}|$'); ax.set_yticks([1e-7, 1e-4, 1e-1])
ax.legend(loc='upper right', fontsize=fs - 5, ncol=2, columnspacing=0.8); ax.set_title('Thermal Depletion'); label(ax, 'A')
ax = axs[1]
for h0, c in zip((2.35, 2.4), rocket(2, 0.3, 0.65)):
    j = np.argmin(abs(hs - h0)); dm = M[:, j] - 0.5
    m = (beta > 15) & (np.abs(dm) > FLOOR); m &= np.arange(len(beta)) <= np.nonzero(m)[0][-1]
    bb, y = beta[m], dm[m]; sc = np.arcsinh(y / FLOOR)
    f = lambda p: np.arcsinh((np.exp(p[0] - bb * p[1]) - np.exp(p[2] - bb * p[3])) / FLOOR) - sc
    p = min((least_squares(f, [np.log(0.05), d1, np.log(0.05), d2], bounds=([-20, 0, -20, 0], [5, 1, 5, 1])) for d1 in (0.03, 0.08, 0.15) for d2 in (0.03, 0.08, 0.15)), key=lambda r: r.cost).x
    ax.plot(beta, np.arcsinh(dm / FLOOR), color=c, label=r'$h = %gJ$: $\Delta_\uparrow = %.3fJ$, $\Delta_\downarrow = %.3fJ$' % (h0, p[1], p[3]))
    ax.plot(bb, np.arcsinh((np.exp(p[0] - bb * p[1]) - np.exp(p[2] - bb * p[3])) / FLOOR), 'k--', lw=1.5)
ax.axhline(0, color=GREY, lw=1.2)
yt = np.array([-1e-3, -1e-5, 0, 1e-5, 1e-3]); ax.set_yticks(np.arcsinh(yt / FLOOR)); ax.set_yticklabels([r'$-10^{-3}$', r'$-10^{-5}$', r'$0$', r'$10^{-5}$', r'$10^{-3}$'])
ax.set(xlim=(15, 150), ylim=(np.arcsinh(-3e-3 / FLOOR), np.arcsinh(3e-2 / FLOOR)), xlabel=r'$\beta J$', ylabel=r'$m_z - \frac{1}{2}$'); ax.legend(loc='lower right', fontsize=fs - 6)
ax.set_title(r'Particles and Holes, $m_z = \frac{1}{2}$'); label(ax, 'B')
save(fig, 'S_depletion')
