"""Render the documentation schematics with NumPy and Matplotlib.

    uv run --no-project --with matplotlib --with numpy --with h5py python docs/scripts/draw_figures.py
"""

from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ASSETS = Path(__file__).resolve().parents[1] / "src" / "assets"
COILS = Path(__file__).resolve().parents[2] / "src" / "cunibs" / "coils"


class Palette(NamedTuple):
    ink: str
    muted: str
    accent: str
    second: str


THEMES = {
    "light": Palette("#262626", "#6b6b6b", "#a6482a", "#2f6690"),
    "dark": Palette("#e2e3e5", "#a3a4a8", "#eda98e", "#8dbbe0"),
}


def save(fig, name, theme):
    suffix = "-dark" if theme == "dark" else ""
    fig.savefig(ASSETS / f"docs-{name}{suffix}.png", dpi=200, transparent=True)
    plt.close(fig)


def arrow(ax, start, end, color, style="-|>", lw=1.35, scale=11, **kwargs):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle=style, mutation_scale=scale, lw=lw, color=color, **kwargs
        )
    )


def plain_axes(ax, p):
    ax.set(yticks=[], xticks=[])
    ax.spines[["top", "right"]].set_visible(False)
    for name in ("bottom", "left"):
        ax.spines[name].set_color(p.muted)
        ax.spines[name].set_linewidth(0.75)


def draw_placement(theme, p):
    fig, ax = plt.subplots(figsize=(5.8, 2.3))
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.05, top=0.96)
    ax.set(xlim=(-2.65, 2.65), ylim=(-0.7, 1.47))
    ax.axis("off")

    x = np.linspace(-2.3, 2.3, 240)
    ax.plot(x, -0.08 * x**2, color=p.ink, lw=1.35)
    ax.text(2.03, -0.47, "Scalp", color=p.ink, ha="center", va="top")

    coil_height = 0.81
    ax.add_patch(
        Rectangle(
            (-0.9, coil_height), 1.8, 0.15, lw=1.4, edgecolor=p.ink, facecolor=p.ink, alpha=0.82
        )
    )
    ax.text(0, 1.15, "Coil", color=p.ink, ha="center", va="center")
    arrow(ax, (0.9, coil_height + 0.075), (2.35, coil_height + 0.075), p.ink)
    ax.text(1.67, 0.68, "Handle direction", color=p.ink, ha="center", va="top")

    arrow(ax, (0, 0.06), (0, coil_height), p.accent, style="<->", scale=10, shrinkA=0, shrinkB=0)
    ax.text(-0.13, 0.43, "Coil gap", color=p.accent, ha="right", va="center")
    ax.scatter([0], [0], color=p.ink, s=16, zorder=3)
    ax.plot([0, 0], [-0.08, -0.21], color=p.muted, lw=0.75)
    ax.text(0, -0.29, "Projected centre", color=p.muted, ha="center", va="top")
    save(fig, "placement", theme)


def draw_focality(theme, p):
    fig, ax = plt.subplots(figsize=(5.8, 2.65))
    fig.subplots_adjust(left=0.135, right=0.96, bottom=0.25, top=0.96)
    x = np.linspace(0, 1, 1001)
    density = 20 * x * (1 - x) ** 3
    cumulative_volume = 1 - (1 - x) ** 4 * (1 + 4 * x)
    reference = np.interp(0.999, cumulative_volume, x)
    threshold = reference / 2

    ax.fill_between(
        x, 0, density, where=x >= threshold, interpolate=True, facecolor=p.accent, alpha=0.23
    )
    ax.plot(x, density, color=p.ink, lw=1.6)
    ax.vlines(threshold, 0, 2.19, color=p.accent, lw=1.2)
    ax.vlines(reference, 0, 0.77, color=p.muted, lw=1, linestyle=(0, (3, 3)))
    ax.set(xlim=(0, 1.02), ylim=(0, 2.27), yticks=[])
    ax.set_xticks([threshold, reference], [r"$0.5\,P_{99.9}$", r"$P_{99.9}$"])
    ax.tick_params(axis="x", length=0, pad=8)
    ax.get_xticklabels()[0].set_color(p.accent)
    ax.get_xticklabels()[1].set_color(p.muted)
    ax.set_xlabel(r"Electric field magnitude, $|E|$", labelpad=7, color=p.ink)
    ax.set_ylabel("Volume density", labelpad=10, color=p.ink)
    ax.spines[["top", "right"]].set_visible(False)
    for name in ("bottom", "left"):
        ax.spines[name].set_color(p.muted)
        ax.spines[name].set_linewidth(0.75)
    save(fig, "focality", theme)


def box(ax, x, y, width, height, label, edge, p, fontsize=10.5):
    for face, line in ((edge, "none"), ("none", edge)):
        ax.add_patch(
            FancyBboxPatch(
                (x - width / 2, y - height / 2), width, height,
                boxstyle="round,pad=0,rounding_size=0.06",
                facecolor=face, alpha=0.14 if face != "none" else 1.0, edgecolor=line, lw=1.1,
            )
        )
    ax.text(x, y, label, color=p.ink, ha="center", va="center", fontsize=fontsize, linespacing=1.3)


def draw_pipeline(theme, p):
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    ax.set(xlim=(0, 5.3), ylim=(-0.22, 2.22))
    ax.axis("off")

    xs = (0.65, 1.97, 3.29, 4.61)
    width, height = 1.16, 0.62
    top, bottom = 1.62, 0.38
    once = ("Mesh and\nscalp surface", "Conductivity matrix,\npreconditioner", "Recovery\noperator",
            "Element volumes,\ntissue tags")
    each = ("Coil field at\nmesh nodes", "Solve for\npotential", "Recover\nfield",
            "Summaries,\nROI means")
    for x, upper, lower in zip(xs, once, each, strict=True):
        box(ax, x, top, width, height, upper, p.muted, p)
        box(ax, x, bottom, width, height, lower, p.accent, p)
        arrow(ax, (x, top - height / 2), (x, bottom + height / 2), p.muted, lw=1.0, scale=9)
    for x0, x1 in zip(xs[:-1], xs[1:], strict=True):
        arrow(ax, (x0 + width / 2, bottom), (x1 - width / 2, bottom), p.accent, lw=1.1, scale=9)

    ax.text(0.07, top + height / 2 + 0.17, "Built once per head model, kept on the GPU",
            color=p.muted, ha="left", va="center", fontsize=11)
    ax.text(0.07, bottom - height / 2 - 0.17, "Run for each placement", color=p.accent,
            ha="left", va="center", fontsize=11)
    save(fig, "pipeline", theme)


def draw_handle_angles(theme, p):
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    ax.set(xlim=(-1.45, 1.75), ylim=(-1.15, 1.28), aspect="equal")
    ax.axis("off")

    ax.add_patch(Circle((0, 0), 1.0, facecolor=p.muted, alpha=0.08, edgecolor="none"))
    for angle in (30, 60, 90, 120, 150):
        a = np.deg2rad(angle)
        arrow(ax, (0, 0), (0.82 * np.sin(a), 0.82 * np.cos(a)), p.muted, lw=1.0, scale=9, shrinkA=0)
        ax.text(1.0 * np.sin(a), 1.0 * np.cos(a), f"{angle}°", color=p.muted,
                ha="center", va="center", fontsize=10)
    arrow(ax, (0, 0), (0, 0.82), p.accent, lw=1.7, scale=10, shrinkA=0)
    ax.text(0, 1.04, "0°: toward Cz", color=p.accent, ha="center", va="center", fontsize=10.5)

    ax.scatter([0], [0], color=p.ink, s=20, zorder=3)
    ax.text(-0.12, -0.08, "C3 on\nthe scalp", color=p.ink, ha="right", va="top", fontsize=10.5)
    save(fig, "handle-angles", theme)


def direct_axes(ax, p, xlabel, ylabel):
    plain_axes(ax, p)
    ax.set_xlabel(xlabel, color=p.ink, labelpad=6, fontsize=11)
    ax.set_ylabel(ylabel, color=p.ink, labelpad=6, fontsize=11)


def draw_recovery_points(theme, p):
    fig, ax = plt.subplots(figsize=(5.8, 2.6))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14, top=0.97)

    def field(x):
        return 1.0 + 0.5 * np.sin(2.4 * x + 0.2)

    x = np.linspace(0, 2.0, 400)
    nodes = np.linspace(0, 2.0, 6)
    ax.vlines(nodes, 0.4, 1.3, color=p.muted, lw=0.5, alpha=0.3, zorder=0)
    ax.plot(x, field(x), color=p.ink, lw=1.4)
    for x0, x1 in zip(nodes[:-1], nodes[1:], strict=True):
        mean = np.mean(field(np.linspace(x0, x1, 50)))
        ax.plot([x0 + 0.01, x1 - 0.01], [mean, mean], color=p.second, lw=3, solid_capstyle="butt")
    ax.scatter(nodes, field(nodes), color=p.accent, s=34, zorder=4)

    for y, label, color in ((1.66, "Exact field", p.ink),
                            (1.52, "Solver: one value per element", p.second),
                            (1.38, "Recovered: one value per node", p.accent)):
        ax.text(1.02, y, label, color=color, ha="left", va="center", fontsize=10.5)
    direct_axes(ax, p, "Position along a row of elements", "Field")
    ax.set(xlim=(-0.04, 2.04), ylim=(0.4, 1.75))
    save(fig, "recovery-points", theme)


def mode_colors(p):
    return {"harmonic": p.accent, "spr_tissue": p.muted, "spr_global": p.second}


def draw_recovery_interface(theme, p):
    def gm(x):
        return 1.0 - 0.08 * x

    def csf(x):
        return (1.0 / 6.0) * (1.0 - 0.1 * x)

    left, right = np.arange(-3, 1), np.arange(0, 4)
    reported = {
        "harmonic": (gm(left), csf(right)),
        "spr_tissue": (np.r_[gm(left[:-1]), gm(-0.5)], np.r_[csf(0.5), csf(right[1:])]),
        "spr_global": (np.r_[gm(left[:2]), 0.93 * gm(-1), 0.6], np.r_[0.6, 1.6 * csf(1), csf(right[2:])]),
    }
    notes = {
        "harmonic": "one fitted value\nper side",
        "spr_tissue": "one value per side,\naveraged at the boundary",
        "spr_global": "one blended value,\nwrong on both sides",
    }
    colors = mode_colors(p)

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.3), sharey=True)
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.2, top=0.9, wspace=0.08)
    dense_l, dense_r = np.linspace(-3, 0, 200), np.linspace(0, 3, 200)
    for ax, mode in zip(axes, ("spr_global", "spr_tissue", "harmonic"), strict=True):
        color = colors[mode]
        ax.axvspan(-3.3, 0, color=p.accent, alpha=0.05, lw=0)
        ax.axvspan(0, 3.3, color=p.second, alpha=0.05, lw=0)
        ax.axvline(0, color=p.muted, lw=0.7)
        lv, rv = reported[mode]
        line_l = np.interp(dense_l, left, lv)
        line_r = np.interp(dense_r, right, rv)
        ax.fill_between(dense_l, gm(dense_l), line_l, color=color, alpha=0.28, lw=0)
        ax.fill_between(dense_r, csf(dense_r), line_r, color=color, alpha=0.28, lw=0)
        if mode == "spr_global":
            ax.plot(np.r_[left, right[1:]], np.r_[lv, rv[1:]], color=color, lw=1.8, marker="o",
                    markersize=4.5)
        else:
            ax.plot(left, lv, color=color, lw=1.8, marker="o", markersize=4.5)
            ax.plot(right, rv, color=color, lw=1.8, marker="o", markersize=4.5)
        for xs, exact in ((dense_l, gm(dense_l)), (dense_r, csf(dense_r))):
            ax.plot(xs, exact, color=p.ink, lw=1.0, linestyle=(0, (3, 2)), zorder=5)
        ax.set_title(mode, color=color, fontsize=11.5, family="DejaVu Sans Mono", pad=6)
        ax.text(0.5, -0.06, notes[mode], transform=ax.transAxes, color=p.ink, ha="center",
                va="top", fontsize=9.5)
        ax.set(xlim=(-3.3, 3.3), ylim=(0, 1.5), xticks=[], yticks=[])
        ax.spines[["top", "right"]].set_visible(False)
        for name in ("bottom", "left"):
            ax.spines[name].set_color(p.muted)
            ax.spines[name].set_linewidth(0.75)
        ax.text(-1.65, 1.41, "Gray matter", color=p.ink, ha="center", va="center", fontsize=9.5)
        ax.text(1.65, 1.41, "CSF", color=p.ink, ha="center", va="center", fontsize=9.5)
    axes[0].text(-1.65, 0.3, "dashed:\nexact field", color=p.ink, ha="center", va="center",
                 fontsize=9)
    axes[0].set_ylabel("Field normal to the boundary", color=p.ink, fontsize=10.5)
    save(fig, "recovery-interface", theme)


def draw_depth_probes(theme, p):
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    ax.set(xlim=(-30, 32), ylim=(-31, 4.5))
    ax.axis("off")

    layers = (("Scalp", 0, 5, p.muted, 0.12), ("Bone", 5, 11, p.muted, 0.26),
              ("CSF", 11, 14, p.second, 0.12), ("Gray matter", 14, 17, p.accent, 0.2),
              ("White matter", 17, 29, p.muted, 0.06))
    for name, top, bottom, color, alpha in layers:
        ax.add_patch(Rectangle((-28, -bottom), 56, bottom - top, facecolor=color, alpha=alpha, lw=0))
        ax.text(-27, -(top + bottom) / 2, name, color=p.ink, ha="left", va="center", fontsize=10)
    ax.plot([-28, 28], [0, 0], color=p.ink, lw=1.2)

    ax.plot([0, 0], [0, -27.5], color=p.ink, lw=0.9, linestyle=(0, (2, 2)))
    arrow(ax, (0, -26.5), (0, -29.5), p.ink, lw=0.9, scale=9)
    ax.text(1.2, -28.6, "inward normal", color=p.ink, ha="left", va="center", fontsize=10)
    ax.scatter([0], [0], color=p.ink, s=22, zorder=4)
    ax.text(0, 1.6, "Projected scalp point", color=p.ink, ha="center", va="bottom", fontsize=10.5)

    arrow(ax, (4, -0.3), (4, -13.7), p.muted, style="<->", lw=0.9, scale=9, shrinkA=0, shrinkB=0)
    ax.text(5.2, -7.0, "depth_to_surface_mm", color=p.muted, ha="left", va="center",
            fontsize=9.5, family="DejaVu Sans Mono")

    depths = (0, 2, 4, 6, 8, 10)
    ax.scatter([0] * len(depths), [-14 - d for d in depths], color=p.accent, s=18, zorder=4)
    for d in depths:
        ax.text(-2.2, -14 - d, f"{d} mm" if d == 10 else f"{d}", color=p.accent, ha="right",
                va="center", fontsize=9.5)
    ax.add_patch(Circle((0, -24), 2.0, facecolor=p.accent, alpha=0.12, edgecolor=p.accent, lw=0.9))
    ax.text(5.2, -17.0, "Depth probes along\nthe same line", color=p.accent, ha="left",
            va="center", fontsize=10.5)
    ax.text(5.2, -24, "Each probe is a sphere\nof radius_mm", color=p.accent, ha="left",
            va="center", fontsize=10)
    ax.plot([2.3, 4.7], [-24, -24], color=p.accent, lw=0.7)
    save(fig, "depth-probes", theme)


def draw_candidate_grid(theme, p):
    from matplotlib.colors import LinearSegmentedColormap

    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    ax.set(xlim=(-31, 46), ylim=(-23.5, 23.5), aspect="equal")
    ax.axis("off")

    radius, spacing = 20.0, 5.0
    g = np.arange(-radius, radius + 0.1, spacing)
    gx, gy = np.meshgrid(g, g)
    inside = gx**2 + gy**2 <= radius**2
    cx, cy = gx[inside], gy[inside]
    score = np.exp(-((cx - 6) ** 2 + (cy + 4) ** 2) / 180)
    low = "#e4e4e4" if theme == "light" else "#55585e"
    cmap = LinearSegmentedColormap.from_list("score", [low, p.accent])
    ax.add_patch(Circle((0, 0), radius + 2.5, facecolor=p.muted, alpha=0.06, edgecolor="none"))
    ax.scatter(cx, cy, c=score, cmap=cmap, s=48, zorder=3, edgecolors="none")
    ax.scatter([0], [0], marker="+", color=p.ink, s=70, zorder=5, linewidths=1.4)

    best = int(np.argmax(score))
    bx, by = cx[best], cy[best]
    ax.add_patch(Circle((bx, by), 2.2, facecolor="none", edgecolor=p.ink, lw=1.3, zorder=4))
    angle = np.deg2rad(35)
    arrow(ax, (bx, by), (bx + 8 * np.sin(angle), by + 8 * np.cos(angle)), p.ink, lw=1.6,
          scale=10, shrinkA=2.5, zorder=5)

    a = np.deg2rad(205)
    edge = (radius * np.cos(a), radius * np.sin(a))
    ax.plot([0, edge[0]], [0, edge[1]], color=p.muted, lw=0.8, linestyle=(0, (2, 2)), zorder=2)
    ax.text(edge[0] - 1.2, edge[1] - 1.0, "radius_mm", color=p.muted, ha="right", va="top",
            fontsize=9.5, family="DejaVu Sans Mono")

    ax.plot([10, 15], [17.5, 17.5], color=p.ink, lw=0.8)
    for x in (10, 15):
        ax.plot([x, x], [16.6, 18.4], color=p.ink, lw=0.8)
    ax.plot([15.5, 24.5], [17.5, 17.5], color=p.muted, lw=0.5)
    ax.text(25, 17.5, "spacing_mm", color=p.ink, ha="left", va="center", fontsize=9.5,
            family="DejaVu Sans Mono")

    ax.plot([bx + 2.4, 24.5], [by - 1.0, -9], color=p.muted, lw=0.5)
    ax.text(25, -9, "Best centre and\nhandle direction", color=p.ink, ha="left", va="center",
            fontsize=10.5)

    bar = np.linspace(0, 1, 100)[None, :]
    ax.imshow(bar, cmap=cmap, extent=(25, 41, 3.0, 5.0), aspect="auto", zorder=3)
    ax.text(25, 7.6, "Candidate score", color=p.ink, ha="left", va="center", fontsize=10.5)
    ax.text(25, 0.6, "low", color=p.muted, ha="left", va="center", fontsize=9.5)
    ax.text(41, 0.6, "high", color=p.muted, ha="right", va="center", fontsize=9.5)
    save(fig, "candidate-grid", theme)


def draw_coil_models(theme, p):
    import h5py

    with h5py.File(COILS / "MagVenture_C-B70.h5") as f:
        dipoles = f["dipoles"][:]
    xy = dipoles[:, :2] * 1000
    mz = dipoles[:, 5]
    order = np.argsort(np.abs(mz))
    xy, mz = xy[order], mz[order]
    strength = np.abs(mz) / np.abs(mz).max()
    colors = np.where(mz[:, None] > 0, np.array(plt.matplotlib.colors.to_rgb(p.accent)),
                      np.array(plt.matplotlib.colors.to_rgb(p.second)))
    rgba = np.c_[colors, 0.25 + 0.75 * strength]

    lo, hi = xy.min(axis=0), xy.max(axis=0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 17), np.linspace(lo[1], hi[1], 17))

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.9))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.86, wspace=0.05)
    for ax in axes:
        ax.set(xlim=(lo[0] - 12, hi[0] + 12), ylim=(lo[1] - 8, hi[1] + 8), aspect="equal")
        ax.axis("off")
    axes[0].scatter(xy[:, 0], xy[:, 1], s=7, c=rgba, edgecolors="none")
    axes[0].set_title("The coil model cuNIBS uses\n1596 dipoles in 6 layers", color=p.ink,
                      fontsize=10.5)
    axes[1].scatter(xy[:, 0], xy[:, 1], s=7, c=p.muted, alpha=0.12, edgecolors="none")
    axes[1].scatter(gx.ravel(), gy.ravel(), s=9, color=p.ink, edgecolors="none")
    axes[1].set_title("The ADM's stand-in\n17 × 17 grid in each of 2 layers", color=p.ink,
                      fontsize=10.5)
    save(fig, "coil-models", theme)


DRAWINGS = (
    draw_placement,
    draw_focality,
    draw_pipeline,
    draw_handle_angles,
    draw_recovery_points,
    draw_recovery_interface,
    draw_depth_probes,
    draw_candidate_grid,
    draw_coil_models,
)

if __name__ == "__main__":
    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans"})
    for theme, palette in THEMES.items():
        plt.rcParams.update({"text.color": palette.ink})
        for draw in DRAWINGS:
            draw(theme, palette)
