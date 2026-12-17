"""Shared loaders for the ruby-lattice finite-T data (TensorNetworkQuantumSimulator.jl output)."""
import numpy as np, os
from scipy.integrate import cumulative_trapezoid
from scipy.signal import savgol_filter

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = REPO + '/data/original'            # runs of the original submission
RESUB = REPO + '/data/resubmission'       # runs made for the resubmission
FIGDIR = os.environ.get('RUBY_FIGDIR', REPO + '/manuscript/Figures/')   # set RUBY_FIGDIR to write elsewhere
PREVIEW = REPO + '/code/figures/preview/'; os.makedirs(PREVIEW, exist_ok=True)
LAM_HONEY = 0.32306594720219 / 2   # Kasteleyn/Wannier honeycomb dimer entropy per vertex = 0.161533
LAM_BETHE = 0.5 * np.log(4 / 3)    # Bethe-lattice (z=3) dimer entropy per vertex = 0.143841
S0_EXACT, S0_BETHE = LAM_HONEY / 3, LAM_BETHE / 3   # per spin (3 spins per simplex)

# Ref. [7] (Ghosh & Mila) iPEPS D=12 ground-state energies
REF_HS = np.asarray([0.0,0.1,0.2,0.3,0.4,0.45,0.475,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.65,1.7,1.8,1.9,2.0,
    2.05,2.075,2.1,2.115,2.125,2.15,2.2,2.22,2.25,2.27,2.3,2.4,2.5,2.6,2.7,2.8,2.9,3.0,3.1,3.2,3.3,3.4,
    3.425,3.45,3.475,3.5,3.525,3.55,3.6,3.65,3.7,3.75,3.8,3.825,3.85,3.875,3.9,3.92,3.94,3.96,3.98,4.0])
REF_ES = np.asarray([-0.4988871876569778,-0.4988870961311726,-0.4988864098059027,-0.4988839148551171,-0.4988777231179045,
    -0.4988887888809131,-0.4991453520632723,-0.49963534946056054,-0.5027200567792384,-0.5072157200147343,-0.512787681744839,
    -0.5193571599703546,np.nan,-0.5356623323706222,-0.5454533029251724,-0.5562400242587472,-0.5679302675861122,
    -0.5805914794428354,-0.5943006482726434,-0.6004674230780518,-0.6088056761685261,-0.625467059194154,-0.6421336103399632,
    -0.6588002512160752,-0.6671384009556395,-0.6713043593093411,-0.677829982632919,-0.6808958606400797,-0.6830229545221426,
    -0.6895217179386158,-0.702077309733231,np.nan,-0.7143618199387444,-0.7194183406265017,-0.7270603103998133,
    -0.7519886802570479,-0.7771481908919399,-0.8028787182649637,-0.8292242045538893,-0.8561615102068858,-0.8837023952006787,
    -0.9119183281920047,-0.9408809401899144,-0.9707086087852973,-1.0014818734063347,-1.0331994337536816,-1.0412777788860232,
    -1.0482835058528284,-1.056616995673194,-1.0657996775609586,-1.0735354444464262,-1.082087574567398,-1.0994772730523348,
    -1.1170928372707423,-1.1349611300023241,-1.1531059477999084,-1.171533403061604,-1.180884979051426,-1.1903496712471486,
    -1.199916661234927,-1.209582403348404,-1.2173632980363422,-1.2252462181733137,-1.233248287828157,-1.2414016945503223,
    -1.2499771727840716])

def thermo(betas, es, smooth=True):
    """C_v and entropy from e(beta) (BP or loop-corrected); s(0)=ln2."""
    db = betas[1] - betas[0]
    cv = -betas**2 * np.gradient(es, db, edge_order=2)
    if smooth:
        cs = savgol_filter(cv, window_length=101, polyorder=2)
        cv = np.concatenate((cv[:100], cs[100:]))
    s = cumulative_trapezoid(-es, x=betas, initial=0) + np.log(2) + betas * es
    return cv, s

def lc_terms(betas, logz, logz_lc, window=51):
    """Loop correction per spin. The cooling codes store log_zs_lc = log_zs + w/2 with w the single-hexagon
    weight (loop_weight - 1), i.e. the correction per triangle. A two-site cell has 6 spins and one hexagon, so the
    correction to ln Z per spin is w/6 = (log_zs_lc - log_zs)/3. Returns Delta(beta) and dDelta/dbeta."""
    dl = (np.asarray(logz_lc) - np.asarray(logz)) / 3
    dls = savgol_filter(dl, min(window, len(dl) - (1 - len(dl) % 2)), 2) if len(dl) > 7 else dl
    return dls, np.gradient(dls, betas)

def load_run(chi, h, beta_max, kind='V2', folder='ThermalStateResultsFullDiagram'):
    """BP energy, C_v and entropy (thermodynamic integration of the energy, s(0) = ln 2), and the first order
    loop corrected (LC) entropy s_LC = s_BP + Delta - beta dDelta/dbeta with Delta the per-spin hexagon correction."""
    f = os.path.join(ROOT, folder, f'BPChi{chi}h{h}Beta{beta_max}{kind}.npz')
    d = dict(np.load(f))
    b = d['betas']
    out = dict(betas=b, e=d['bp_es'], m=-d['bp_szs'])
    out['cv'], out['s'] = thermo(b, d['bp_es'])
    if 'log_zs_lc' in d:
        dl, dlp = lc_terms(b, d['log_zs'], d['log_zs_lc'])
        out.update(delta_lc=dl, e_lc=d['bp_es'] - dlp, s_lc=out['s'] + dl - b * dlp)
    if 'corr_lengths' in d and len(d['corr_lengths']) == len(b):
        out['xi'] = d['corr_lengths']
    return out

def load_196(h):
    """D = 196: energies from the original run (beta <= 100) and the Float32 second order resume (beta > 100);
    loop correction from the resume. Accumulated log Z of both runs is not used (see analysis/julia/fresh.jl)."""
    o = np.load(f'{ROOT}/ThermalStateResultsFullDiagram/BPChi196h{h}Beta100.0CorrLength.npz')
    n = np.load(RESUB + f'/BPChi196h{h}Beta100.0to300.0_F32_2ndorder.npz')
    b = np.r_[o['betas'], n['betas']]; e = np.r_[o['bp_es'], n['bp_es']]
    s = np.log(2) + b * e - cumulative_trapezoid(e, b, initial=0)
    dl, dlp = lc_terms(n['betas'], n['log_zs'], n['log_zs_lc'], window=21)
    s_lc = np.full(len(b), np.nan); e_lc = np.full(len(b), np.nan); k = len(o['betas'])
    s_lc[k:] = s[k:] + dl - n['betas'] * dlp; e_lc[k:] = n['bp_es'] - dlp
    return dict(betas=b, e=e, s=s, s_lc=s_lc, e_lc=e_lc, m=-np.r_[o['bp_szs'], n['bp_szs']])

# entropy of honeycomb dimers per spin: Bethe (BP), Bethe + single hexagons (first order loop correction), exact
S0_LC1 = (LAM_BETHE + 0.5 * np.log(1 + 1 / 64)) / 3

def load_heatmaps():
    hs = np.round(np.arange(0, 4.0001, 0.025), 3)
    E, M = [], []
    for h in hs:
        d = np.load(f'{ROOT}/HeatMaps/BPChi96h{round(h,3) if h>0 else 0.0}Beta200.0.npz')
        betas = d['betas']; E.append(d['bp_es']); M.append(-d['bp_szs'])
    E, M = np.array(E).T, np.array(M).T            # shape (nbeta, nh)
    CV, S = np.zeros_like(E), np.zeros_like(E)
    for j in range(len(hs)):
        CV[:, j], S[:, j] = thermo(betas, E[:, j])
    return hs, betas, E, M, CV, S
