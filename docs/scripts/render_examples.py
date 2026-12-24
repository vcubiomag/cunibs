"""Run the documentation's code examples on the SimNIBS Ernie model and draw their output figures.

    uv run --with matplotlib python -m docs.scripts.render_examples <folder containing m2m_ernie>

Every example runs exactly as the pages print it, combined the way the page text says, in a
temporary working directory. A failing example stops the script. What the examples print goes to
stdout, to check against the expected output on the pages. Needs the GPU and the cuNIBS
environment.
"""

from __future__ import annotations

import contextlib
import re
import runpy
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle

from benchmarks import _surfaces
from cunibs import Coil, Placement, Subject
from docs.scripts.style import ROOT, arrow, save, score_colormap, themes

if TYPE_CHECKING:
    from collections.abc import Mapping

    from docs.scripts.style import Palette

DOCS = ROOT / "docs" / "src" / "content" / "docs"
FIELD_COLORS = ["#2b2d42", "#4b3f72", "#8e3b74", "#d1495b", "#f08c4b", "#fbd38d", "#fff4d6"]
# The map shows a disc of this radius around the coil axis.
MAP_RADIUS_MM = 50.0


def blocks(page: Path) -> list[str]:
    found = re.findall(r"```python\n(.*?)```", page.read_text(), re.DOTALL)
    return [textwrap.dedent(block) for block in found]


def examples() -> dict[str, str]:
    def in_subject(block: str) -> str:
        """The block continues the ``with`` block of the subject before it, as its page says."""
        return textwrap.indent(block, "    ")

    first = blocks(DOCS / "start/first-simulation.mdx")
    compare = blocks(DOCS / "guides/compare-placements.mdx")
    region = blocks(DOCS / "guides/region-and-depth.mdx")
    uq = blocks(DOCS / "guides/conductivity-uncertainty.mdx")
    optimize = blocks(DOCS / "guides/optimize-placement.mdx")
    recovery = blocks(DOCS / "concepts/field-recovery.mdx")
    before_solve = first[0].partition("    result = ")[0]
    return {
        "first-simulation": first[0],
        "compare-placements": compare[0] + compare[1],
        "region-and-depth": region[0] + in_subject(region[1]) + region[2],
        "conductivity-uncertainty": uq[0] + region[0] + in_subject(uq[1]) + uq[2],
        "targeted-placement": optimize[0],
        "optimize-placement": optimize[1] + in_subject(optimize[2]) + optimize[3],
        "process-a-cohort": blocks(DOCS / "guides/process-a-cohort.mdx")[0],
        "field-recovery": before_solve + in_subject(recovery[1]),
        "coils": blocks(DOCS / "inputs/coils.mdx")[-1],
        "readme": blocks(ROOT / "README.md")[0],
    }


def run(name: str, code: str) -> dict:
    """Run one example in the working directory; what it leaves in its global names."""
    print(f"== {name}", flush=True)
    script = Path(f"{name}.py")
    script.write_text(code)
    left = runpy.run_path(str(script), run_name="__main__")
    plt.close("all")
    return left


def line_plot(p: Palette, name: str, x, series: Mapping, xlabel: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    fig.subplots_adjust(left=0.13, right=0.8, bottom=0.18, top=0.95)
    for (label, y), color in zip(series.items(), (p.accent, p.second), strict=False):
        ax.plot(x, y, color=color, lw=1.6, marker="o", markersize=4.5)
        ax.text(
            x[-1] + 0.03 * (x[-1] - x[0]), y[-1], label, color=color, va="center", fontsize=10.5
        )
    ax.set(xticks=x, xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y")
    save(fig, name, p)


def draw_histogram(p: Palette, samples: np.ndarray) -> None:
    low, median, high = np.quantile(samples, [0.025, 0.5, 0.975])
    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.18, top=0.86)
    ax.hist(samples, bins="auto", color=p.second, alpha=0.75, edgecolor="none")
    top = ax.get_ylim()[1]
    ax.axvspan(low, high, color=p.accent, alpha=0.1, lw=0)
    ax.axvline(median, color=p.accent, lw=1.4)
    ax.text(median, top * 1.04, "median", color=p.accent, ha="center", fontsize=10)
    ax.text(high, top * 1.04, "central 95%", color=p.accent, fontsize=10)
    ax.set(
        ylim=(0, top), xlabel="Mean cortical field magnitude (V/m)", ylabel="Conductivity draws"
    )
    save(fig, "example-uq-histogram", p)


def draw_search(p: Palette, xy: np.ndarray, score: np.ndarray, handle_xy: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.4), layout="constrained")
    points = ax.scatter(
        xy[:, 0], xy[:, 1], c=score, cmap=score_colormap(p), s=26, edgecolors="none"
    )
    ax.scatter([0], [0], s=150, facecolors="none", edgecolors=p.ink, linewidths=1.2)
    arrow(ax, (0, 0), 6 * handle_xy / np.linalg.norm(handle_xy), p.ink, lw=1.5)
    ax.set(aspect="equal", xlabel="Patch axis 1 (mm)", ylabel="Patch axis 2 (mm)")
    bar = fig.colorbar(points, fraction=0.05, pad=0.02, shrink=0.85, label="Target score (V/m)")
    bar.outline.set_linewidth(0.5)
    save(fig, "example-placement-search", p)


def gray_matter_map(mesh_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cortex under the first example's coil in the coil plane: each triangle's corners in mm,
    its field in V/m, and its shading, from the farthest triangle to the nearest."""
    with Subject.from_mesh(mesh_path) as subject:
        placement = Placement("C3", handle_deg=45)
        result = subject.simulate(
            Coil.load("MagStim_D70"), placement, didt=1.0e6, magnitude=True
        )
        mesh = subject.mesh
    frame = result.transform
    local = (mesh.nodes_mm - frame[:3, 3]) @ frame[:3, :3]
    tris, elements = _surfaces.cortex(mesh)
    near = np.linalg.norm(local[tris, :2].mean(axis=1), axis=1) < 1.1 * MAP_RADIUS_MM
    tris, elements = tris[near], elements[near]
    order = np.argsort(-local[tris, 2].mean(axis=1))
    tris, elements = tris[order], elements[order]
    normal = _surfaces.area_normals(local, tris)
    facing = np.abs(normal[:, 2]) / np.linalg.norm(normal, axis=1)
    return local[tris, :2], result.magnE[elements], 0.72 + 0.28 * facing


def draw_field_map(
    p: Palette, corners: np.ndarray, field: np.ndarray, light: np.ndarray
) -> None:
    colors = plt.cm.ScalarMappable(
        Normalize(0, np.percentile(field, 99.9)),
        LinearSegmentedColormap.from_list("field", FIELD_COLORS),
    )
    rgb = colors.to_rgba(field)[:, :3] * light[:, None]
    fig, ax = plt.subplots(figsize=(4.6, 4.3), layout="constrained")
    surface = PolyCollection(list(corners), facecolors=rgb, edgecolors=rgb, linewidths=0.15)
    ax.add_collection(surface)
    surface.set_clip_path(Circle((0, 0), MAP_RADIUS_MM, transform=ax.transData))
    ax.set(xlim=(-51, 51), ylim=(-51, 51), aspect="equal")
    ax.axis("off")
    dark = "#1a1a1a"
    ax.scatter([0], [0], marker="+", s=90, color="white", linewidths=2.6, zorder=3)
    ax.scatter([0], [0], marker="+", s=70, color=dark, linewidths=1.2, zorder=4)
    arrow(ax, (0, 5), (0, 22), dark, lw=1.4)
    ax.text(
        2.5, 20, "handle", color=dark, fontsize=9.5, va="center",
        bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.8},
    )  # fmt: skip
    bar = fig.colorbar(
        colors, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02, aspect=30,
        label="Field magnitude (V/m)",
    )  # fmt: skip
    bar.outline.set_linewidth(0.5)
    save(fig, "example-field-map", p)


def main() -> None:
    model = Path(sys.argv[1]).resolve() / "m2m_ernie"
    with tempfile.TemporaryDirectory() as work, contextlib.chdir(work):
        Path("m2m_ernie").symlink_to(model)
        Path("subjects").mkdir()
        Path("subjects/m2m_ernie").symlink_to(model)
        left = {name: run(name, code) for name, code in examples().items()}
    surface = gray_matter_map(model / "ernie.msh")
    sweep, probes = left["compare-placements"]["data"], left["region-and-depth"]
    search = left["optimize-placement"]
    for palette in themes():
        line_plot(
            palette, "example-angle-sweep", sweep["angle_deg"],
            {"Peak": sweep["peak_V_per_m"], "99th percentile": sweep["p99_V_per_m"]},
            "Handle angle from posterior (°)", "Gray matter field (V/m)",
        )  # fmt: skip
        line_plot(
            palette, "example-depth-profile", probes["depths_mm"], {"Mean |E|": probes["values"]},
            "Depth below the cortical point (mm)", "Mean field magnitude (V/m)",
        )  # fmt: skip
        draw_histogram(palette, left["conductivity-uncertainty"]["samples"])
        draw_search(
            palette, search["xy"], search["search"].center_objective, search["handle_xy"]
        )
        draw_field_map(palette, *surface)


if __name__ == "__main__":
    main()
