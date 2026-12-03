import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

OUT = '/mnt/home/jtindall/Documents/Ruby/FiniteT_Ruby_Lattice/resub/Figures/'
COL1, COL2 = 3.375, 7.0          # PRL column widths (in)
INK, INK2, MUTED = '#0b0b0b', '#52514e', '#9a9893'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET, RED = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#4a3aa7', '#e34948'
LIQ = '#dfe9f6'   # band shading for the simplex-liquid window

def chi_colors(chis):
    """Sequential single-hue ramp (light -> dark) for bond dimension."""
    cmap = sns.color_palette('mako_r', as_cmap=True)
    chis = list(chis)
    lo, hi = np.log(min(chis)), np.log(max(chis))
    return {c: cmap(0.25 + 0.7 * ((np.log(c) - lo) / (hi - lo) if hi > lo else 1)) for c in chis}

def setup():
    mpl.rcParams.update({
        'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'],
        'text.latex.preamble': r'\usepackage{amsmath}\usepackage{amssymb}',
        'font.size': 8, 'axes.labelsize': 8.5, 'axes.titlesize': 8.5, 'legend.fontsize': 7,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
        'axes.linewidth': 0.6, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'text.color': INK,
        'xtick.color': INK2, 'ytick.color': INK2, 'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
        'xtick.top': True, 'ytick.right': True,
        'lines.linewidth': 1.2, 'lines.markersize': 3.5, 'legend.frameon': False, 'legend.handlelength': 1.6,
        'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42,
    })

def panel_label(ax, s, x=-0.02, y=1.0, **kw):
    ax.text(x, y, r'\textbf{(%s)}' % s, transform=ax.transAxes, ha='right', va='bottom', fontsize=9, **kw)

def inset_style(ax):
    ax.tick_params(labelsize=6.2, length=2)
    for sp in ax.spines.values(): sp.set_linewidth(0.5)
    ax.patch.set_facecolor('white')
