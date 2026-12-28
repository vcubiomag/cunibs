"""Draw the documentation's figures of the manuscripts' results.

    uv run --no-project --with matplotlib --with numpy python -m docs.scripts.paper_figures

The recovery convergence is the recovery paper's manufactured-solution table; rerun this after that
paper's `make_figures.py` regenerates it. The placement-search and uncertainty comparisons are
numbers from the cuNIBS paper's text, in `ADM_ERROR` and `UQ_TIME_S`; update them with the paper.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from docs.scripts.style import ROOT, mode_colors, save, themes

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from docs.scripts.style import Palette

# tab:adm-crosscode: the median error of the estimated score against forward FEM, as a fraction.
ADM_ERROR = {
    "MagVenture C-B70": {"cuNIBS": 3.2e-6, "ADM": 0.156},
    "MagStim D70": {"cuNIBS": 4.0e-6, "ADM": 0.0142},
}
# sec:results:uq and sec:discussion:uq.
UQ_TIME_S = {
    "cuNIBS, 500 draws": 1.2,
    "SimNIBS polynomial chaos,\n58 solves": 58 * 14.4,
    "SimNIBS, one solve per draw,\n500 draws": 500 * 14.4,
}


def draw_recovery_convergence(p: Palette) -> None:
    table = ROOT / "manuscripts" / "recovery" / "figures" / "convergence_sphere.dat"
    # The line above the column names says what wrote the table.
    rows = np.genfromtxt(table, names=True, skip_header=1)
    h = rows["h"]
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    fig.subplots_adjust(left=0.13, right=0.8, bottom=0.17, top=0.96)
    for mode, color in mode_colors(p).items():
        error = 100 * rows[mode]
        ax.plot(h, error, color=color, lw=1.8, marker="o", markersize=4.5)
        ax.text(
            h[-1] / 1.12, error[-1], mode,
            color=color, va="center", fontsize=10.5, family="monospace",
        )  # fmt: skip
    ax.set(xscale="log", yscale="log")
    ax.invert_xaxis()
    ax.set_xticks(h, [f"{v:g}" for v in h])
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.grid(axis="y")
    ax.set_xlabel("Element size (mm), finer to the right")
    ax.set_ylabel("Error at the boundary (%)")
    save(fig, "recovery-convergence", p)


def _named_rows(ax: Axes, names: list[str]) -> None:
    """One named row per entry on the y axis, against a logarithmic x axis without minor ticks."""
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xscale("log")
    ax.minorticks_off()


def draw_adm_accuracy(p: Palette) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 2.3))
    fig.subplots_adjust(left=0.25, right=0.97, bottom=0.27, top=0.95)
    _named_rows(ax, list(ADM_ERROR))
    colors = {"cuNIBS": p.accent, "ADM": p.second}
    for y, errors in enumerate(ADM_ERROR.values()):
        ends = 100 * errors["cuNIBS"], 100 * errors["ADM"]
        ax.plot(ends, [y, y], color=p.muted, lw=0.8, alpha=0.5, zorder=1)
        for method, error in errors.items():
            ax.scatter(100 * error, y, s=60, color=colors[method], zorder=3)
            ax.text(
                100 * error, y + 0.2, f"{method} {100 * error:.2g}%",
                color=colors[method], ha="center", va="bottom", fontsize=9.5,
            )  # fmt: skip
    ax.set(xlim=(5e-5, 200), ylim=(-0.5, len(ADM_ERROR) - 0.1))
    ax.set_xticks(
        [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100],
        ["0.0001", "0.001", "0.01", "0.1", "1", "10", "100"],
    )
    ax.set_xlabel("Median error of the estimated score (%)")
    save(fig, "adm-accuracy", p)


def draw_uq_time(p: Palette) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 2.4))
    fig.subplots_adjust(left=0.43, right=0.95, bottom=0.25, top=0.95)
    _named_rows(ax, list(UQ_TIME_S))
    for y, (name, seconds) in enumerate(UQ_TIME_S.items()):
        color = p.accent if name.startswith("cuNIBS") else p.second
        ax.barh(y, seconds, color=color, alpha=0.85, height=0.55)
        if seconds < 60:
            text = f"{seconds:.1f} s"
        elif seconds < 3600:
            text = f"{seconds / 60:.0f} min"
        else:
            text = f"{seconds / 3600:.0f} h"
        ax.text(seconds * 1.15, y, text, va="center", fontsize=10)
    ax.invert_yaxis()
    ax.set(xlim=(1, 6e4))
    ax.set_xticks([1, 60, 3600], ["1 s", "1 min", "1 h"])
    ax.set_xlabel("Time for one placement")
    save(fig, "uq-time", p)


if __name__ == "__main__":
    for palette in themes():
        draw_recovery_convergence(palette)
        draw_adm_accuracy(palette)
        draw_uq_time(palette)
