"""Spin s of the thermally excited magnetization carriers in the m_z = 0 plateau.
With H(h) = H(0) - h S^z, a dilute gas of carriers with S^z = +-s gives m_z ~ exp(-beta E) sinh(beta s h) (any prefactor),
so at fixed beta the ratio m(h2)/m(h1) = sinh(beta s h2)/sinh(beta s h1) determines s without fitting E.
Free spin-1/2 defects created in pairs (law of mass action) give s = 1/2; S = 1 magnons give s = 1."""
import sys; sys.path.insert(0, '/mnt/home/jtindall/Documents/Ruby/analysis')
import numpy as np, os
from scipy.optimize import brentq
from ruby_data import *

def s_from_ratio(beta, h1, h2, m1, m2):
    f = lambda s: np.log(np.sinh(beta * s * h2) / np.sinh(beta * s * h1)) - np.log(m2 / m1)
    try: return brentq(f, 0.02, 3.0)
    except ValueError: return np.nan

def heatmap_series(h):
    hs, b, E, M, CV, S = load_heatmaps(); j = np.argmin(abs(hs - h)); return b[1:], np.abs(M[1:, j])
def fresh_series(D, h, prec):
    f = f'/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/Fresh_Chi{D}h{h}Beta0.0to50.0_F{prec}_2ndorder.npz'
    if not os.path.exists(f): return None
    d = np.load(f); return d['betas'], np.abs(d['bp_szs'])

pairs = [(0.125, 0.175), (0.225, 0.275)]
betas = [20, 25, 30, 35, 40, 45]
print('carrier spin s from m(h2)/m(h1) at fixed beta')
for label, get in [('D=96 (heat map)', lambda h: heatmap_series(h)), ('D=64 F32', lambda h: fresh_series(64, h, 32)), ('D=128 F32', lambda h: fresh_series(128, h, 32))]:
    for h1, h2 in pairs:
        a, c = get(h1), get(h2)
        if a is None or c is None: print(f'  {label:16s} h={h1}/{h2}: not available'); continue
        row = []
        for B in betas:
            if B > min(a[0][-1], c[0][-1]): row.append('   -  '); continue
            m1 = np.interp(B, a[0], a[1]); m2 = np.interp(B, c[0], c[1])
            row.append(f'{s_from_ratio(B, h1, h2, m1, m2):6.3f}' if min(m1, m2) > 3e-6 else ' noise')
        print(f'  {label:16s} h={h1}/{h2}: ' + ' '.join(f'b{B}:{v}' for B, v in zip(betas, row)))
