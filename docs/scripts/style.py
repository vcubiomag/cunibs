"""The palettes and the helpers the documentation's figures share."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch

if TYPE_CHECKING:
    from collections.abc import Iterator

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

plt.switch_backend("agg")

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs" / "src" / "assets"
DASHED = (0, (3, 2))


class Palette(NamedTuple):
    suffix: str
    ink: str
    muted: str
    accent: str
    second: str
    faint: str


PALETTES = (
    Palette("", "#262626", "#6b6b6b", "#a6482a", "#2f6690", "#e4e4e4"),
    Palette("-dark", "#e2e3e5", "#a3a4a8", "#eda98e", "#8dbbe0", "#55585e"),
)


def themes() -> Iterator[Palette]:
    """The palettes of the light and the dark theme, each while it is Matplotlib's default."""
    for p in PALETTES:
        with plt.rc_context(
            {
                "font.size": 13,
                "text.color": p.ink,
                "axes.labelcolor": p.ink,
                "axes.labelsize": 11,
                "axes.edgecolor": p.muted,
                "axes.linewidth": 0.75,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "grid.color": p.muted,
                "grid.alpha": 0.2,
                "grid.linewidth": 0.6,
                "xtick.color": p.muted,
                "xtick.labelcolor": p.ink,
                "xtick.labelsize": 10,
                "xtick.major.size": 3,
                "ytick.color": p.muted,
                "ytick.labelcolor": p.ink,
                "ytick.labelsize": 10,
                "ytick.major.size": 3,
            }
        ):
            yield p


def save(fig: Figure, name: str, p: Palette) -> None:
    fig.savefig(ASSETS / f"docs-{name}{p.suffix}.png", dpi=200, transparent=True)
    plt.close(fig)


def arrow(
    ax: Axes, start, end, color: str, style: str = "-|>", lw: float = 1.35, scale=11, **kwargs
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle=style, mutation_scale=scale, lw=lw, color=color, **kwargs
        )
    )


def mode_colors(p: Palette) -> dict[str, str]:
    return {"harmonic": p.accent, "spr_tissue": p.muted, "spr_global": p.second}


def score_colormap(p: Palette) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("score", [p.faint, p.accent])
