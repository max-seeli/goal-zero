"""Shared ICML plot settings; use with ``plt.rc_context(icml_rc(...))``."""

from pathlib import Path

import matplotlib.pyplot as plt
from tueplots import bundles

WALL_COLOR = "#cdd1d5"


def icml_rc(*, column="half", rel_width=1.0, nrows=1, ncols=1, usetex=False):
    """Return shared ICML rcParams with relative figure sizing and fixed fonts.

    ``column='half'`` is one paper column; ``'full'`` spans both.
    ``rel_width`` scales that width, preserving the preset aspect ratio.
    The ICML 2024 preset is the ICML preset supplied by tueplots 0.2.6.
    Without LaTeX, use Matplotlib's bundled STIX fonts for reproducible
    Times-style text and math without system font dependencies.
    """
    rc = bundles.icml2024(column=column, nrows=nrows, ncols=ncols, usetex=usetex)
    if not usetex:
        rc.update({"font.serif": ["STIXGeneral"], "mathtext.fontset": "stix"})
    rc.update({
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "figure.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.figsize": tuple(size * rel_width for size in rc["figure.figsize"]),
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    return rc


def save_figure(fig, path, *, bbox_inches="tight"):
    """Export tightly cropped PDF, SVG, and PNG, then close."""
    paths = [Path(path).with_suffix(f".{extension}") for extension in ("pdf", "svg", "png")]
    for output in paths:
        fig.savefig(output, bbox_inches=bbox_inches)
    plt.close(fig)
    return paths
