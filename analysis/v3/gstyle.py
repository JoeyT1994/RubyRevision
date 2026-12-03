"""Figure style following the GBP paper (Tindall, Sommers, Kappen): native-size figures,
shared legend on top, light panel background, purple palette, red dotted references."""
import sys; sys.path.insert(0, '/mnt/home/jtindall/Documents/Ruby/analysis')
import numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from ruby_data import *

OUT = '/mnt/home/jtindall/Documents/Ruby/FiniteT_Ruby_Lattice/resub/Figures/'
SCR = '/tmp/claude-2043/-mnt-home-jtindall-Documents-Ruby/d851243a-3588-4a97-9d36-1fc35050bc84/scratchpad/'
COL, FULL = 3.375, 7.0
INK, BG, GRID = '#231f20', '#f8f9f9', '#e3e2e3'
PURPLE, LPURPLE, VLPURPLE, DPURPLE = '#813aa1', '#ac7ec1', '#d2b9dd', '#4b1f61'
REF, CORAL, GRAY = '#d62f3a', '#f68f91', '#6f6d6d'
# bond dimension: light -> dark purple
DCOL = {16: '#dcc6e6', 32: '#c7a2d8', 64: '#b07fc8', 96: '#8f4fae', 128: '#6b2a8a', 144: '#4b1a62', 196: '#2a0b38'}

def setup():
    mpl.rcParams.update({
        'text.usetex': True, 'font.family': 'serif', 'text.latex.preamble': r'\usepackage{amsmath}',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7.5,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.facecolor': BG, 'axes.edgecolor': INK,
        'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
        'axes.linewidth': 0.6, 'lines.linewidth': 1.4, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'legend.frameon': False, 'legend.handlelength': 2.0,
        'axes.titlelocation': 'left', 'axes.titlepad': 3, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        'pdf.fonttype': 42, 'savefig.dpi': 300})

def title(ax, letter, text):
    ax.set_title(r'%s. %s' % (letter, text), loc='left')

def toplegend(fig, handles, labels, ncol, y=1.0):
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False,
               columnspacing=1.2, handletextpad=0.5)

def inset(ax, rect):
    a = ax.inset_axes(rect); a.set_facecolor('white'); a.tick_params(labelsize=6, length=1.8)
    for sp in a.spines.values(): sp.set_linewidth(0.5)
    return a

def save(fig, name):
    fig.savefig(OUT + name + '.pdf'); fig.savefig(SCR + name + '.png', dpi=200)
