"""Plot helpers: skeletons drawn in the canonical frame, shared colours."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import FINGERS  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, RED, GREY = "#2a78d6", "#eb6834", "#e34948", "#a3a29c"
FINGER_COLORS = {"thumb": "#eb6834", "index": "#2a78d6", "middle": "#1baf7a", "ring": "#6250d6",
                 "pinky": "#e87ba4"}  # fmt: skip


def style(ax, grid: bool = True):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    if grid:
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)


def draw_hand(ax, c: np.ndarray, title: str | None = None, alpha: float = 1.0, fit: bool = False,
              lw: float = 2.0):  # fmt: skip
    """Draw canonical landmarks (21, 2), y up. ``fit`` zooms on the hand."""
    for name, j in FINGERS.items():
        chain = [0, *j]
        ax.plot(c[chain, 0], c[chain, 1], color=FINGER_COLORS[name], lw=lw, alpha=alpha,
                solid_capstyle="round")  # fmt: skip
    palm = [0, 5, 9, 13, 17, 0]
    ax.plot(c[palm, 0], c[palm, 1], color=GREY, lw=1, alpha=alpha)
    ax.scatter(c[:, 0], c[:, 1], s=6, color=INK, zorder=3, alpha=alpha)
    ax.set_aspect("equal")
    if fit:
        cx, cy = (c[:, 0].min() + c[:, 0].max()) / 2, (c[:, 1].min() + c[:, 1].max()) / 2
        r = max(np.ptp(c[:, 0]), np.ptp(c[:, 1])) / 2 + 0.15
        ax.set_xlim(cx - r, cx + r)
        ax.set_ylim(cy - r, cy + r)
    else:
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-0.4, 2.8)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9, color=INK)


def new_fig(w: float, h: float):
    fig = plt.figure(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    return fig
