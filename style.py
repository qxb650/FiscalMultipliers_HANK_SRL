import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from matplotlib.colors import LinearSegmentedColormap


#######################
# 0. paper geometry   #
#######################

TEXTWIDTH_IN = 6.14
HALF_W = 0.588 * TEXTWIDTH_IN  
FULL_W = 1.20 * TEXTWIDTH_IN   

# default panel aspect ratio (height / width per panel)
ASPECT = 0.85

#######################
# 1. color code        #
#######################

COLORS = {
    'ink':   '#1A1A1A',
    'muted': '#8C8C8C',
    'navy':  '#0057FF',
    'rust':  '#D4A017',
    'wine':  '#E31B23',
    'teal':  '#00A896',
    'green': '#0FA958',  # fixed role: "truncated history" everywhere it appears
    'violet': '#7B4FA3',  # "approx. agg." in the diagnostics figures (rust in the expected-output density)
    'grid':  '#B0B0B0',
}

# fixed-order categorical cycle for "series 1, 2, 3, ..." use cases
CATEGORICAL = [COLORS['navy'], COLORS['wine'], COLORS['rust'], COLORS['teal']]

# Color families
FAMILIES = {
    'blue':  {'light': '#7FA6D9', 'medium': COLORS['navy'], 'dark': '#1B4F91'},
    'red':   {'light': '#E8935E', 'medium': COLORS['wine'], 'dark': '#7A1E1E'},
    'green': {'light': '#92DDB3', 'medium': COLORS['green'], 'dark': '#0B7A3F'},
}

def sequential(n, light=0.85, dark=0.15):
    cmap = mpl.colormaps['Blues']
    return [cmap(x) for x in np.linspace(1 - light, 1 - dark, n)]

#######################
# 2. fonts and sizes  #
#######################

FONT = {
    'family': 'serif',
    'serif':  ['Palatino', 'Palatino Linotype', 'STIX Two Text', 'DejaVu Serif'],
    'mathtext': 'stix',
    'size':      10,
    'label':     11.5,
    'legend':    9.5,
    'title':     11.5,
    'suptitle':  12.5,
}

def apply_style():
    """Call once per session/notebook, before creating any figure."""

    plt.rcParams.update({
        # fonts
        'font.family': FONT['family'],
        'font.serif':  FONT['serif'],
        'mathtext.fontset': FONT['mathtext'],
        'font.size':        FONT['size'],
        'axes.labelsize':   FONT['label'],
        'axes.titlesize':   FONT['title'],
        'legend.fontsize':  FONT['legend'],
        'xtick.labelsize':  FONT['size'],
        'ytick.labelsize':  FONT['size'],
        'figure.titlesize': FONT['suptitle'],

        # color cycle: fixed categorical order, no default tab10
        'axes.prop_cycle': mpl.cycler(color=CATEGORICAL),

        # grid: light dashed gray, behind data
        'axes.grid':      True,
        'axes.axisbelow': True,
        'grid.color':     COLORS['grid'],
        'grid.alpha':     0.5,
        'grid.linestyle': '--',
        'grid.linewidth': 0.6,

        # axes/spines: keep the top/right spines but light, matches a clean print look
        'axes.edgecolor': COLORS['grid'],
        'axes.linewidth': 0.8,

        # figure/save
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02,

        'lines.linewidth': 1.8,
        'lines.markersize': 5,
    })

#######################
# 3. figure sizes     #
#######################


def half_size(aspect=ASPECT):

    return (HALF_W, HALF_W * aspect)

def full_size(ncol, nrow=1, aspect=ASPECT, legend_band=0.0):

    panel_w = FULL_W / ncol
    panel_h = panel_w * aspect
    return (FULL_W, nrow * panel_h + legend_band)
