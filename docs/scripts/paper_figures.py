"""Build documentation figures from the data behind the manuscripts' figures.

    uv run --no-project --with matplotlib --with numpy python docs/scripts/paper_figures.py

The cortical maps come from the cuNIBS paper's map rasters and the recovery convergence from the
recovery paper's manufactured-solution tables. Rerun this after `make_maps.py` or the recovery
paper's `make_figures.py` regenerates them. The placement-search and uncertainty comparisons are
numbers from the cuNIBS paper's text, in `PAPER`; update them with the paper.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from draw_figures import THEMES, mode_colors, save
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[2]
CUNIBS = ROOT / "manuscripts" / "cunibs" / "figures"
RECOVERY = ROOT / "manuscripts" / "recovery" / "figures"

# tab:adm-crosscode (median error of the estimated score against forward FEM, as a fraction) and
# the uncertainty timings of sec:results:uq and sec:discussion:uq, in seconds.
PAPER = {
    "adm_error": {
        "MagVenture C-B70": {"cuNIBS": 1.5e-5, "ADM": 0.159},
        "MagStim D70": {"cuNIBS": 6.2e-5, "ADM": 0.0141},
    },
    "uq_time_s": {
        "cuNIBS, 500 draws": 3.6,
        "SimNIBS polynomial chaos,\n58 solves": 58 * 14.4,
        "SimNIBS, one solve per draw,\n500 draws": 500 * 14.4,
    },
}


def colormaps(path):
    found = re.findall(r"colormap=\{(\w+)\}\{([^}]*)\}", path.read_text())
    return {
        name: LinearSegmentedColormap.from_list(name, [f"#{h}" for h in re.findall(r"HTML=\((\w{6})\)", spec)])
        for name, spec in found
    }


def table(path):
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    header = lines[0].split()
    return [dict(zip(header, line.split(), strict=True)) for line in lines[1:]]


def colorbar(fig, ax, cmap, lo, hi, label, p, ticks):
    bar = fig.colorbar(
        plt.cm.ScalarMappable(Normalize(lo, hi), cmap), ax=ax, orientation="horizontal",
        fraction=0.06, pad=0.04, aspect=24, ticks=ticks,
    )
    bar.set_label(label, color=p.ink, fontsize=10)
    bar.ax.tick_params(colors=p.muted, labelsize=9, labelcolor=p.ink, length=2)
    bar.outline.set_edgecolor(p.muted)
    bar.outline.set_linewidth(0.5)


def draw_uq_maps(theme, p):
    cmaps = colormaps(CUNIBS / "maps_colormaps.tex")
    scale = {row["panel"]: row for row in table(CUNIBS / "maps_scale.dat")}
    frame = table(CUNIBS / "maps_frame.dat")[0]
    half = float(frame["half"])
    roi = (float(frame["roi_x"]), float(frame["roi_y"]), float(frame["roi_r"]))

    fig, axes = plt.subplots(1, 2, figsize=(5.8, 3.3), layout="constrained")
    panels = (("a", "Field magnitude", "V/m", (0, 0.5, 1.0, 1.5)),
              ("d", "Variation across draws", "Coefficient of variation (%)", (0, 5, 10, 15)))
    for ax, (panel, title, label, ticks) in zip(axes, panels, strict=True):
        ax.imshow(plt.imread(CUNIBS / f"fig_maps_{panel}.png"), extent=(-half, half, -half, half))
        ax.add_patch(Circle(roi[:2], roi[2], facecolor="none", edgecolor="white", lw=2.0))
        ax.add_patch(Circle(roi[:2], roi[2], facecolor="none", edgecolor="#1a1a1a", lw=0.8,
                            linestyle=(0, (3, 2))))
        ax.text(roi[0], roi[1] + roi[2] + 1.5, "ROI", color="#1a1a1a", ha="center", va="bottom",
                fontsize=9.5, bbox={"boxstyle": "round,pad=0.15", "facecolor": "white",
                                    "edgecolor": "none", "alpha": 0.85})
        ax.set_title(title, color=p.ink, fontsize=11)
        ax.set(xlim=(-half, half), ylim=(-half, half), aspect="equal")
        ax.axis("off")
        row = scale[panel]
        colorbar(fig, ax, cmaps[row["colormap"]], float(row["min"]), float(row["max"]), label, p,
                 ticks)
    save(fig, "uq-maps", theme)


def draw_recovery_convergence(theme, p):
    rows = table(RECOVERY / "convergence_sphere.dat")
    h = np.array([float(r["h"]) for r in rows])
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    fig.subplots_adjust(left=0.13, right=0.8, bottom=0.17, top=0.96)
    for mode, color in mode_colors(p).items():
        error = 100 * np.array([float(r[mode]) for r in rows])
        ax.plot(h, error, color=color, lw=1.8, marker="o", markersize=4.5)
        ax.text(h[-1] / 1.12, error[-1], mode, color=color, ha="left", va="center", fontsize=10.5,
                family="DejaVu Sans Mono")
    ax.set(xscale="log", yscale="log")
    ax.invert_xaxis()
    ax.set_xticks(h, [f"{v:g}" for v in h])
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.spines[["top", "right"]].set_visible(False)
    for name in ("bottom", "left"):
        ax.spines[name].set_color(p.muted)
        ax.spines[name].set_linewidth(0.75)
    ax.tick_params(colors=p.muted, labelcolor=p.ink, labelsize=10, length=3)
    ax.grid(axis="y", color=p.muted, alpha=0.2, lw=0.6)
    ax.set_xlabel("Element size (mm), finer to the right", color=p.ink, fontsize=11)
    ax.set_ylabel("Error at the boundary (%)", color=p.ink, fontsize=11)
    save(fig, "recovery-convergence", theme)


def style_axes(ax, p):
    ax.spines[["top", "right"]].set_visible(False)
    for name in ("bottom", "left"):
        ax.spines[name].set_color(p.muted)
        ax.spines[name].set_linewidth(0.75)
    ax.tick_params(colors=p.muted, labelcolor=p.ink, labelsize=10, length=3)


def draw_adm_accuracy(theme, p):
    rows = PAPER["adm_error"]
    fig, ax = plt.subplots(figsize=(5.8, 2.3))
    fig.subplots_adjust(left=0.25, right=0.97, bottom=0.27, top=0.95)
    colors = {"cuNIBS": p.accent, "ADM": p.second}
    for y, (coil, errors) in enumerate(rows.items()):
        ax.plot([100 * errors["cuNIBS"], 100 * errors["ADM"]], [y, y], color=p.muted, lw=0.8,
                alpha=0.5, zorder=1)
        for method, error in errors.items():
            ax.scatter(100 * error, y, s=60, color=colors[method], zorder=3)
            label = f"{method} {100 * error:.2g}%"
            ax.text(100 * error, y + 0.2, label, color=colors[method], ha="center", va="bottom",
                    fontsize=9.5)
    ax.set_yticks(range(len(rows)), list(rows))
    ax.set_xscale("log")
    ax.set(xlim=(5e-4, 200), ylim=(-0.5, len(rows) - 0.1))
    ax.set_xticks([1e-3, 1e-2, 0.1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off()
    style_axes(ax, p)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Median error of the estimated score (%)", color=p.ink, fontsize=11)
    save(fig, "adm-accuracy", theme)


def draw_uq_time(theme, p):
    rows = PAPER["uq_time_s"]
    fig, ax = plt.subplots(figsize=(5.8, 2.4))
    fig.subplots_adjust(left=0.43, right=0.95, bottom=0.25, top=0.95)
    labels = list(rows)
    for y, label in enumerate(labels):
        seconds = rows[label]
        color = p.accent if label.startswith("cuNIBS") else p.second
        ax.barh(y, seconds, color=color, alpha=0.85, height=0.55)
        text = f"{seconds:.1f} s" if seconds < 60 else (
            f"{seconds / 60:.0f} min" if seconds < 3600 else f"{seconds / 3600:.0f} h")
        ax.text(seconds * 1.15, y, text, color=p.ink, va="center", fontsize=10)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set(xlim=(1, 6e4))
    ax.set_xticks([1, 60, 3600], ["1 s", "1 min", "1 h"])
    ax.minorticks_off()
    style_axes(ax, p)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Time for one placement", color=p.ink, fontsize=11)
    save(fig, "uq-time", theme)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans"})
    for theme, palette in THEMES.items():
        plt.rcParams.update({"text.color": palette.ink})
        draw_uq_maps(theme, palette)
        draw_recovery_convergence(theme, palette)
        draw_adm_accuracy(theme, palette)
        draw_uq_time(theme, palette)
