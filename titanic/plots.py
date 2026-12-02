"""Shared chart styling and plotting helpers (static PNGs for the README)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import MultipleLocator, PercentFormatter  # noqa: E402

# Palette: categorical slots 1-2, a one-hue sequential ramp, neutral chart chrome.
BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#84b9f3", "#2370cd", "#0e3d7e"])


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def rate_bars(ax, labels, rates, counts=None, reference=None, color=BLUE):
    """Vertical bars of survival rate with a value label on every bar."""
    x = np.arange(len(labels))
    bars = ax.bar(x, rates, width=0.6, color=color)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", visible=False)
    texts = [f"{r:.0%}" for r in rates]
    for t in ax.bar_label(bars, labels=texts, padding=3, fontsize=9, color=INK):
        t.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1.0})  # keeps labels legible over the reference line
        t.set_zorder(4)
    if counts is not None:
        for xi, n in zip(x, counts):
            ax.text(xi, -0.11, f"n={n}", ha="center", va="top", fontsize=7.5, color=INK_2,
                    transform=ax.get_xaxis_transform())
    if reference is not None:
        ax.axhline(reference, color=INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    return bars
