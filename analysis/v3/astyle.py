"""Plot style of Plot_Antonio.py (set_plotting_parameters): usetex, fs = 20, lw = 3, thick axes and ticks,
seaborn 'rocket' for bond dimension, whitesmoke insets, titles over panels and bold 'A.' panel labels.
Figures are drawn at native size (~6 in per panel) and scaled into the column, as for the original figures."""
import sys; sys.path.insert(0, '/mnt/home/jtindall/Documents/Ruby/analysis')
import numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap, PowerNorm
from ruby_data import *

OUT = '/mnt/home/jtindall/Documents/Ruby/FiniteT_Ruby_Lattice/resub/Figures/'
SCR = '/tmp/claude-2043/-mnt-home-jtindall-Documents-Ruby/d851243a-3588-4a97-9d36-1fc35050bc84/scratchpad/'
fs, lw = 20, 3
CRIMSON, MINT, LAV, BLUE, GREY, HTSE = '#a82e5f', '#91e1c6', '#9a7fdc', '#324ab9', '#808080', '#5b8def'

def set_plotting_parameters():
    mpl.rc('text', usetex=True)
    mpl.rcParams.update({'pdf.fonttype': 42, 'font.family': 'serif', 'text.latex.preamble': r'\usepackage{amsmath}',
        'axes.linewidth': 2, 'xtick.major.size': 10, 'xtick.major.width': 1.5, 'ytick.major.size': 10, 'ytick.major.width': 1.5,
        'xtick.minor.size': 5, 'xtick.minor.width': 1, 'ytick.minor.size': 5, 'ytick.minor.width': 1, 'lines.linewidth': lw,
        'xtick.labelsize': fs, 'ytick.labelsize': fs, 'font.size': fs, 'axes.titlesize': fs + 2, 'legend.fontsize': fs - 3,
        'legend.fancybox': True, 'legend.framealpha': 1, 'legend.edgecolor': '#cccccc', 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05})
set_plotting_parameters()

def rocket(n, lo=0.0, hi=0.85):
    """n bond-dimension colours from the rocket palette (dark -> light)."""
    return [plt.get_cmap('rocket')(x) for x in np.linspace(lo, hi, n)]
def rocket_cmap(a, b):
    return ListedColormap(sns.color_palette('rocket', 256)[a:b])
def label(ax, letter, x=-0.16, y=1.08):
    ax.text(x, y, r'\textbf{%s.}' % letter, transform=ax.transAxes, fontsize=fs + 4, ha='left', va='bottom')
def inset(ax, rect):
    ia = ax.inset_axes(rect); ia.set_facecolor('whitesmoke')
    for sp in ia.spines.values(): sp.set_linewidth(1.5)
    ia.tick_params(labelsize=fs - 4, length=6, width=1.2)
    return ia
def zoombox(ax, x0, x1, y0, y1):
    ax.fill_between([x0, x1], y0, y1, color='whitesmoke', zorder=0); ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color='lightgray', lw=1.5, zorder=0)
def save(fig, name):
    fig.savefig(OUT + name + '.pdf'); fig.savefig(SCR + name + '.png', dpi=60)
def broken(al, ar, size=14):
    """Join two side-by-side axes into one broken x axis: hide the inner spines and draw // marks at the break."""
    al.spines['right'].set_visible(False); ar.spines['left'].set_visible(False)
    al.tick_params(axis='y', which='both', right=False); ar.tick_params(axis='y', which='both', left=False, labelleft=False)
    kw = dict(marker=[(-1, -1.5), (1, 1.5)], markersize=size, linestyle='none', color='k', mec='k', mew=1.8, clip_on=False)
    al.plot([1, 1], [0, 1], transform=al.transAxes, **kw); ar.plot([0, 0], [0, 1], transform=ar.transAxes, **kw)
