"""Plot style matching set_plotting_parameters() in Plot_Antonio.py (the original paper figures)."""
import sys; sys.path.insert(0, '/mnt/home/jtindall/Documents/Ruby/analysis')
import numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rc
import seaborn as sns
from ruby_data import *

OUT = '/mnt/home/jtindall/Documents/Ruby/FiniteT_Ruby_Lattice/resub/Figures/'
SCR = '/tmp/claude-2043/-mnt-home-jtindall-Documents-Ruby/d851243a-3588-4a97-9d36-1fc35050bc84/scratchpad/'
fs, lw = 20, 3
GRAY = 'gray'
INSET_BG = 'whitesmoke'

def setup():
    rc('text', usetex=True)
    mpl.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'
    mpl.rcParams['font.family'] = 'serif'
    mpl.rcParams['pdf.fonttype'] = 42
    mpl.rcParams['axes.linewidth'] = 2
    for ax in 'xy':
        mpl.rcParams[f'{ax}tick.major.size'] = 10; mpl.rcParams[f'{ax}tick.major.width'] = 1.5
        mpl.rcParams[f'{ax}tick.minor.size'] = 5; mpl.rcParams[f'{ax}tick.minor.width'] = 1
    mpl.rcParams['lines.linewidth'] = lw
    mpl.rc('xtick', labelsize=fs); mpl.rc('ytick', labelsize=fs)
    mpl.rcParams.update({'font.size': fs, 'legend.fontsize': fs - 2, 'legend.framealpha': 1.0,
                         'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05})

def dcol(Ds):
    """rocket palette, dark (small D) -> orange (large D), as in the original Figs. 2 and 4."""
    Ds = sorted(Ds); pal = sns.color_palette('rocket', 100)
    idx = np.linspace(12, 62, len(Ds)).astype(int)
    return {D: pal[i] for D, i in zip(Ds, idx)}

def label(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, r'\textbf{%s.}' % s, transform=ax.transAxes, fontsize=fs + 2, ha='left', va='bottom')

def inset(ax, rect):
    a = ax.inset_axes(rect); a.set_facecolor(INSET_BG)
    a.tick_params(labelsize=fs - 4, length=5)
    for sp in a.spines.values(): sp.set_linewidth(1.5)
    return a

def zoombox(ax, x0, x1, y0, y1):
    ax.fill_between([x0, x1], y0, y1, color='lightgray', alpha=0.3, zorder=0, lw=0)
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color='lightgray', lw=1, zorder=0)

def save(fig, name):
    fig.savefig(OUT + name + '.pdf'); fig.savefig(SCR + name + '.png', dpi=70)
