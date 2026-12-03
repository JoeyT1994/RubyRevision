"""Crossover-feature extraction for the (h,T) diagram."""
import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
from ruby_data import *

PLATEAUS = {0: (0.0, 0.0), 1/3: (1/3, 0.0), 1/2: (0.5, 0.0)}

def logT_resample(T, y, n=600, Tmin=0.005, Tmax=2.0):
    """Resample y(T) on a uniform log-T grid and smooth there (removes beta-grid noise at low T)."""
    lt = np.linspace(np.log(Tmin), np.log(Tmax), n)
    f = interp1d(np.log(T[::-1]), y[::-1], bounds_error=False, fill_value=np.nan)
    return np.exp(lt), f(lt)

def c_peak(T, c, Tlo=0.006, Thi=0.3, w=31):
    Tg, cg = logT_resample(T, c)
    cg = savgol_filter(np.nan_to_num(cg), w, 3)
    m = (Tg > Tlo) & (Tg < Thi)
    i = np.argmax(cg[m]); Tp = Tg[m][i]
    # reject edge maxima
    if Tp <= Tg[m][2] or Tp >= Tg[m][-3]: return np.nan, np.nan
    return Tp, cg[m][i]

def lockin_T(T, m, mp, tol=0.005):
    """Highest T below which |m - m_p| < tol for all lower T."""
    bad = np.abs(m - mp) >= tol
    if bad[-1]: return np.nan          # never locks
    idx = np.nonzero(bad)[0]
    return T[idx[-1] + 1] if len(idx) else T[0]

def chi_max_T(T, x, Tlo=0.006, Thi=1.0):
    Tg, xg = logT_resample(T, x)
    xg = savgol_filter(np.nan_to_num(xg), 31, 3)
    m = (Tg > Tlo) & (Tg < Thi)
    i = np.argmax(xg[m]); Tp = Tg[m][i]
    if Tp <= Tg[m][2] or Tp >= Tg[m][-3]: return np.nan
    return Tp

def nearest_plateau(mz):
    for mp in (0, 1/3, 1/2, 2/3):
        if abs(mz - mp) < 0.005: return mp
    return None
