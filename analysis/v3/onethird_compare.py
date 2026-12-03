"""m_z = 1/3 plateau (h = 1.83J): entropy, magnetization and C_v versus D at low temperature, including the new D = 128 run."""
import sys; sys.path.insert(0, '/mnt/home/jtindall/Documents/Ruby/analysis')
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import savgol_filter
from ruby_data import ROOT, thermo
rows = {}
for D, bm in ((32, '1000.0'), (64, '500.0'), (96, '200.0')):
    d = np.load(f'{ROOT}/ThermalStateResults/BPChi{D}h1.83Beta{bm}.npz'); b = d['betas']; cv, s = thermo(b, d['bp_es'])
    rows[D] = dict(b=b, s=s, slc=None, m=-d['bp_szs'], cv=cv)
d = np.load('/mnt/home/jtindall/ceph/Data/Ruby/Resubmission/Fresh_Chi128h1.83Beta0.0to200.0_F32_2ndorder.npz')
b, e = d['betas'], d['bp_es']
s = np.log(2) + b * e - cumulative_trapezoid(e, b, initial=0)
m5 = b >= 10; dl = np.full(len(b), np.nan); dls = savgol_filter(d['delta_lc'][m5] / 3, 21, 2); dl[m5] = dls
slc = np.full(len(b), np.nan); slc[m5] = s[m5] + dls - b[m5] * np.gradient(dls, b[m5])
cv = np.full(len(b), np.nan); cv[m5] = -b[m5] ** 2 * np.gradient(savgol_filter(e[m5], 21, 3), b[m5])
rows[128] = dict(b=b, s=s, slc=slc, m=-d['bp_szs'], cv=cv)
print(f'D=128 reached beta = {b[-1]:.1f}')
print(' D    T=0.02            T=0.01            T=0.0075          T=0.005        (s / m_z)')
for D, r in rows.items():
    out = []
    for T in (0.02, 0.01, 0.0075, 0.005):
        if r['b'][-1] < 1 / T - 1e-6: out.append('      --        '); continue
        i = np.argmin(abs(r['b'] - 1 / T)); out.append(f'{r["s"][i]:+.4f}/{r["m"][i]:.4f}')
    print(f'{D:4d}  ' + '  '.join(out))
print('\n D   C_v peak T   height   s_LC(T=0.01, 0.0075, 0.005) [D=128 only]')
for D, r in rows.items():
    ok = (r['b'] > 40) & np.isfinite(r['cv']); i = np.argmax(np.where(ok, r['cv'], -1))
    extra = '' if r['slc'] is None else '  ' + ' '.join(f'{r["slc"][np.argmin(abs(r["b"] - B))]:+.4f}' for B in (100, 133.3, 200) if r['b'][-1] >= B - 1e-6)
    print(f'{D:4d}  {1 / r["b"][i]:.4f}     {r["cv"][i]:.3f}{extra}')
