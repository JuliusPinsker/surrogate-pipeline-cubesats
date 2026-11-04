# shared look for all thesis diagrams, following the FAPS guideline (section 4.4.2, DIN 461):
# Arial, FAPS colours with one meaning per colour, arrows on the axis labels, the unit in place of the
# second-to-last tick label and a border around the diagram. Figures are drawn at their final size
# (textwidth 16 cm), so they are included in LaTeX without scaling and the font stays at 10 pt.
import sys
import os
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")                           # draw to files, no window needed
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]      # repository root, the folder with common.py
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                                  # so training_data2.csv is found
OUTDIR = ROOT / "analysis" / "output"
OUTDIR.mkdir(parents=True, exist_ok=True)

CM = 1 / 2.54                                   # figure sizes are given in cm
FULL, HALF = 15.5 * CM, 7.6 * CM                # full text width and half of it

# FAPS colour guide (RGB values from DE&EN_Farbvorgaben-Color_Guide-FAPS.pdf)
# sampling groups: FAU blue, FAPS green, grey 1, orange (accent)
COLOR = {"walker": "#002F6C", "rgt": "#97C139", "lfc": "#95A2AB", "molniya": "#F5821F"}
MARKER = {"walker": "o", "rgt": "^", "lfc": "s", "molniya": "D"}       # second cue besides colour
NAME = {"walker": "Walker", "rgt": "RGT", "lfc": "LFC", "molniya": "Molniya"}
# targets: turquoise dark, TF metallic, green dark (never used for anything else)
TARGET_COLOR = {"coverage_pct": "#004359", "mean_gap_min": "#779FB5", "max_gap_min": "#3F5F44"}
TARGET_NAME = {"coverage_pct": "Coverage", "mean_gap_min": "Mean gap", "max_gap_min": "Maximum gap"}
LABELLED, PREDICTED = "#1A1A1A", "#DC1E26"      # labels black, predictions red (FAPS special red)
INK, INK2, GRID = "#1A1A1A", "#555555", "#D1D9DE"   # text, secondary lines, grey 3 for the grid

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "axes.titlesize": 10,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "figure.constrained_layout.use": True, "pdf.fonttype": 42, "legend.frameon": False,
    "savefig.pad_inches": 0.0,
    # formula text (R^2, subscripts) in the same font as the labels, not in the default DejaVu Sans
    "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
})
ARROW = "  →"                               # arrow in the direction of ascent (DIN 461)


def _fmt(v, decimals):
    return f"{v:.{decimals}f}"


def din461(ax, axis, label, unit, ticks, decimals=0):
    # explicit ticks, the second-to-last tick label replaced by the unit, arrow after the label
    ticks = list(ticks)
    labels = [_fmt(v, decimals) for v in ticks]
    if unit and len(ticks) >= 3:
        labels[-2] = unit
    if axis == "x":
        ax.set_xticks(ticks, labels)
        ax.set_xlabel(label + (ARROW if unit is not None else ""))
    else:
        ax.set_yticks(ticks, labels)
        ax.set_ylabel(label + (ARROW if unit is not None else ""))


def save(fig, name, dpi=200):
    # border around the whole diagram, then a PDF for LaTeX and a PNG for slides
    fig.patch.set_edgecolor(INK2)
    fig.patch.set_linewidth(1.0)
    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"{name}.{ext}", dpi=dpi, edgecolor=fig.get_edgecolor())
    plt.close(fig)
