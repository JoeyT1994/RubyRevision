"""Carrier spin with the first order loop correction (D = 64, h = 0.125, 0.15, 0.175).
ln Z_LC / N = ln Z_BP / N + Delta, Delta = per-spin hexagon correction (stored delta_lc / 3, see ruby_data.lc_terms).
The Zeeman term is (h/2) sum sigma^z, so m = -<sigma^z> = (2/beta) d(ln Z/N)/dh and m_LC = m_BP + (2/beta) dDelta/dh."""
import numpy as np, os
from scipy.optimize import brentq
R = '/mnt/home/jtindall/ceph/Data/Ruby/Resubmission'
H = [0.125, 0.15, 0.175]
def load(h):
    f = f'{R}/Fresh_Chi64h{h}Beta0.0to45.0_F32_2ndorder.npz'
    if not os.path.exists(f): return None
    d = np.load(f); return d['betas'], -d['bp_szs'], d['delta_lc'] / 3
def s_from_ratio(beta, h1, h2, m1, m2):
    f = lambda s: np.log(np.sinh(beta * s * h2) / np.sinh(beta * s * h1)) - np.log(m2 / m1)
    try: return brentq(f, 0.02, 3.0)
    except ValueError: return np.nan
runs = [load(h) for h in H]
if any(r is None for r in runs): print('not all runs available'); raise SystemExit
bmax = min(r[0][-1] for r in runs)
print(f'beta_max = {bmax}')
print(' beta   m_BP(0.125)  m_BP(0.175)  dm_LC(0.125)  dm_LC(0.175)   s_BP    s_LC')
for B in (20, 25, 30, 35, 40, 45):
    if B > bmax: break
    m = np.array([np.interp(B, r[0], r[1]) for r in runs]); D = np.array([np.interp(B, r[0], r[2]) for r in runs])
    p = np.polyfit(H, D, 2); dD = np.polyval(np.polyder(p), H)        # dDelta/dh at the three fields
    mlc = m + 2 / B * dD
    print(f' {B:3d}   {m[0]:.4e}   {m[2]:.4e}   {2/B*dD[0]:+.2e}    {2/B*dD[2]:+.2e}    {s_from_ratio(B, H[0], H[2], m[0], m[2]):.3f}   {s_from_ratio(B, H[0], H[2], mlc[0], mlc[2]):.3f}')
