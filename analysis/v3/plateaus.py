"""Plateau diagnostics shared by the crossover diagram and the stability figure."""
from gstyle import *

def load_grid():
    hs, b, E, M, CV, S = load_heatmaps()
    T = 1 / b[1:]
    M, CV, S = M[1:], CV[1:], S[1:]
    CHI = np.gradient(M, hs, axis=1, edge_order=2)
    return hs, b[1:], T, M, CHI, CV, S

def dome(hs, T, M, CHI, mp, delta, chic):
    """T_p(h): highest T such that |m_z - m_p| < delta and chi_m < chic at T and all lower T."""
    Tp = np.full(len(hs), np.nan)
    for j in range(len(hs)):
        ok = (np.abs(M[:, j] - mp) < delta) & (np.abs(CHI[:, j]) < chic)
        if not ok[-1]: continue
        bad = np.nonzero(~ok)[0]
        Tp[j] = T[bad[-1] + 1] if len(bad) else T[0]
    return Tp

def depletion_gap(beta, dm, lo=1e-6, hi=1e-3):
    """Activation gap from |m_z(T) - m_p| ~ exp(-Delta/T) in the asymptotic window above the noise floor."""
    sgn = np.sign(dm[np.argmin(abs(beta - 150))]) if beta[-1] > 150 else np.sign(dm[-1])
    m = (beta > 8) & (sgn * dm > lo) & (sgn * dm < hi)
    idx = np.nonzero(m)[0]
    if len(idx) < 20: return np.nan, np.nan, (np.nan, np.nan), sgn
    blk = max(np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1), key=len)
    bb, ly = beta[blk], np.log(sgn * dm[blk])
    p = np.polyfit(bb, ly, 1)
    return -p[0], np.std(ly - np.polyval(p, bb)), (bb[0], bb[-1]), sgn
