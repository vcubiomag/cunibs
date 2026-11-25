"""Run the documentation's code examples on the SimNIBS Ernie model and draw their output figures.

    python docs/scripts/render_examples.py <dir containing m2m_ernie>

Every example runs exactly as the pages print it, combined the way the page text says, in a
temporary working directory. A failing example stops the script. What each example prints goes
to stdout, to check against the expected output on the pages. Needs the GPU, the cuNIBS
environment, and Matplotlib.
"""

import contextlib
import io
import os
import re
import sys
import tempfile
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from draw_figures import THEMES, save
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "src" / "content" / "docs"
FIELD_COLORS = ["#2b2d42", "#4b3f72", "#8e3b74", "#d1495b", "#f08c4b", "#fbd38d", "#fff4d6"]


def blocks(page):
    text = (DOCS / page if page != "README.md" else ROOT / page).read_text()
    return [textwrap.dedent(b) for b in re.findall(r"```python\n(.*?)```", text, re.S)]


def indent(code):
    return textwrap.indent(code, "    ")


def examples():
    first = blocks("start/first-simulation.mdx")
    compare = blocks("guides/compare-placements.mdx")
    region = blocks("guides/region-and-depth.mdx")
    uq = blocks("guides/conductivity-uncertainty.mdx")
    optimize = blocks("guides/optimize-placement.mdx")
    cohort = blocks("guides/process-a-cohort.mdx")
    recovery = blocks("concepts/field-recovery.mdx")
    coils = blocks("inputs/coils.mdx")
    readme = blocks("README.md")
    # Indented blocks continue the subject block of the block before them, as the pages say.
    region_body = region[1].replace("\n", "\n    ").rstrip()
    uq_body = uq[1].replace("\n", "\n    ").rstrip()
    check_body = optimize[1].replace("\n", "\n    ").rstrip()
    first_open = first[0].split("with Subject.from_mesh")[0]
    return {
        "first-simulation": first[0],
        "compare-placements": compare[0] + compare[1],
        "region-and-depth": region[0] + "    " + region_body.lstrip() + "\n" + region[2],
        "conductivity-uncertainty": uq[0] + region[0] + "    " + uq_body.lstrip() + "\n" + uq[2],
        "optimize-placement": optimize[0] + "    " + check_body.lstrip() + "\n" + optimize[2],
        "process-a-cohort": cohort[0],
        "field-recovery": first_open
        + 'with Subject.from_mesh(model_dir / "ernie.msh") as subject:\n'
        + indent(recovery[1]),
        "coils": coils[-1],
        "readme": readme[0],
    }


def run(name, code):
    out = io.StringIO()
    namespace = {"__name__": "__main__"}
    with contextlib.redirect_stdout(out):
        exec(compile(code, f"<{name}>", "exec"), namespace)
    plt.close("all")
    return namespace, out.getvalue()


def data_axes(ax, p):
    ax.spines[["top", "right"]].set_visible(False)
    for name in ("bottom", "left"):
        ax.spines[name].set_color(p.muted)
        ax.spines[name].set_linewidth(0.75)
    ax.tick_params(colors=p.muted, labelcolor=p.ink, labelsize=10, length=3)


def line_plot(theme, p, name, x, series, xlabel, ylabel, xticks=None):
    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    fig.subplots_adjust(left=0.13, right=0.8, bottom=0.18, top=0.95)
    for (label, y), color in zip(series, (p.accent, p.second), strict=False):
        ax.plot(x, y, color=color, lw=1.6, marker="o", markersize=4.5)
        ax.text(x[-1] + (x[-1] - x[0]) * 0.03, y[-1], label, color=color, va="center", fontsize=10.5)
    data_axes(ax, p)
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.set_xlabel(xlabel, color=p.ink, fontsize=11)
    ax.set_ylabel(ylabel, color=p.ink, fontsize=11)
    ax.grid(axis="y", color=p.muted, alpha=0.2, lw=0.6)
    save(fig, name, theme)


def draw_angle_sweep(theme, p, work):
    data = np.genfromtxt(work / "angle_sweep.csv", delimiter=",", names=True)
    line_plot(theme, p, "example-angle-sweep", data["angle_deg"],
              (("Peak", data["peak_V_per_m"]), ("99th percentile", data["p99_V_per_m"])),
              "Handle angle from the Cz direction (°)", "Gray matter field (V/m)",
              xticks=data["angle_deg"])


def draw_depth_profile(theme, p, ns):
    line_plot(theme, p, "example-depth-profile", np.array(ns["depths_mm"]),
              (("Mean |E|", np.array(ns["values"])),),
              "Depth below the cortical point (mm)", "Mean field magnitude (V/m)",
              xticks=ns["depths_mm"])


def draw_histogram(theme, p, ns):
    samples = np.asarray(ns["samples"])
    low, median, high = np.quantile(samples, [0.025, 0.5, 0.975])
    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.18, top=0.86)
    ax.hist(samples, bins="auto", color=p.second, alpha=0.75, edgecolor="none")
    top = ax.get_ylim()[1]
    ax.axvspan(low, high, color=p.accent, alpha=0.1, lw=0)
    ax.axvline(median, color=p.accent, lw=1.4)
    ax.text(median, top * 1.04, "median", color=p.accent, ha="center", va="bottom", fontsize=10)
    ax.text(high, top * 1.04, "central 95%", color=p.accent, ha="left", va="bottom", fontsize=10)
    ax.set_ylim(0, top)
    data_axes(ax, p)
    ax.set_xlabel("Mean cortical field magnitude (V/m)", color=p.ink, fontsize=11)
    ax.set_ylabel("Conductivity draws", color=p.ink, fontsize=11)
    save(fig, "example-uq-histogram", theme)


def draw_search(theme, p, ns):
    search = ns["search"]
    origin = search.best_center_mm
    offsets = search.centers_mm - origin
    _, _, axes = np.linalg.svd(offsets, full_matrices=False)
    xy = offsets @ axes[:2].T
    handle = (search.best_handle_mm - origin) @ axes[:2].T
    handle = 6 * handle / np.linalg.norm(handle)
    low = "#e4e4e4" if theme == "light" else "#55585e"
    cmap = LinearSegmentedColormap.from_list("score", [low, p.accent])

    fig, ax = plt.subplots(figsize=(5.8, 4.4), layout="constrained")
    points = ax.scatter(xy[:, 0], xy[:, 1], c=search.center_objective, cmap=cmap, s=26,
                        edgecolors="none")
    ax.scatter([0], [0], s=150, facecolors="none", edgecolors=p.ink, linewidths=1.2)
    ax.annotate("", xy=handle, xytext=(0, 0),
                arrowprops={"arrowstyle": "-|>", "color": p.ink, "lw": 1.5, "mutation_scale": 11})
    ax.set_aspect("equal")
    data_axes(ax, p)
    ax.set_xlabel("Patch axis 1 (mm)", color=p.ink, fontsize=11)
    ax.set_ylabel("Patch axis 2 (mm)", color=p.ink, fontsize=11)
    bar = fig.colorbar(points, ax=ax, fraction=0.05, pad=0.02, shrink=0.85)
    bar.set_label("Target score (V/m)", color=p.ink, fontsize=10.5)
    bar.ax.tick_params(colors=p.muted, labelcolor=p.ink, labelsize=9.5)
    bar.outline.set_edgecolor(p.muted)
    bar.outline.set_linewidth(0.5)
    save(fig, "example-placement-search", theme)


def gray_matter_map(model_dir):
    """Project the gray matter surface under the C3 coil onto the coil plane, far to near."""
    from cunibs import Coil, Placement, Subject
    from cunibs.head import read_subject_cap

    cap = read_subject_cap(model_dir)
    placement = Placement(center_mm=cap["C3"], handle_mm=cap["Cz"], distance_mm=4.0)
    with Subject.from_mesh(model_dir / "ernie.msh") as subject:
        result = subject.simulate(Coil.load("MagStim_D70"), placement, didt=1.0e6, magnitude=True)
        mesh = subject.mesh
        nodes, tets, tags = mesh.nodes_mm, mesh.tet_nodes, mesh.tet_tags
        tris = mesh.surf_tris[mesh.surf_tags == 1002]

    gm = np.flatnonzero(tags == 2)
    corners = tets[gm].astype(np.int64)
    faces = np.sort(np.concatenate([corners[:, [1, 2, 3]], corners[:, [0, 2, 3]],
                                    corners[:, [0, 1, 3]], corners[:, [0, 1, 2]]]), axis=1)
    owner = np.tile(gm, 4)
    keys = (faces[:, 0] << 42) | (faces[:, 1] << 21) | faces[:, 2]
    order = np.argsort(keys)
    tri = np.sort(tris.astype(np.int64), axis=1)
    tri_keys = (tri[:, 0] << 42) | (tri[:, 1] << 21) | tri[:, 2]
    at = np.searchsorted(keys[order], tri_keys)
    at = np.minimum(at, len(order) - 1)
    found = keys[order][at] == tri_keys
    tri, values = tri[found], result.magnE[owner[order][at[found]]]

    frame = result.transform
    x_axis, y_axis, z_axis, origin = frame[:3, 0], frame[:3, 1], frame[:3, 2], frame[:3, 3]
    rel = nodes - origin
    uv = np.c_[rel @ x_axis, rel @ y_axis]
    depth = rel @ z_axis
    corners_uv = uv[tri]
    centre_uv = corners_uv.mean(axis=1)
    keep = np.hypot(centre_uv[:, 0], centre_uv[:, 1]) < 55
    tri, values, corners_uv = tri[keep], values[keep], corners_uv[keep]
    p0, p1, p2 = nodes[tri[:, 0]], nodes[tri[:, 1]], nodes[tri[:, 2]]
    normal = np.cross(p1 - p0, p2 - p0)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    light = 0.72 + 0.28 * np.abs(normal @ z_axis)
    far_first = np.argsort(-depth[tri].mean(axis=1))
    return corners_uv[far_first], values[far_first], light[far_first], np.percentile(values, 99.9)


def draw_field_map(theme, p, surface):
    polys, values, light, vmax = surface
    cmap = LinearSegmentedColormap.from_list("field", FIELD_COLORS)
    rgb = cmap(Normalize(0, vmax)(values))[:, :3] * light[:, None]
    fig, ax = plt.subplots(figsize=(4.6, 4.3), layout="constrained")
    surface_patch = PolyCollection(polys, facecolors=rgb, edgecolors=rgb, linewidths=0.15)
    ax.add_collection(surface_patch)
    surface_patch.set_clip_path(Circle((0, 0), 50, transform=ax.transData))
    ax.set(xlim=(-51, 51), ylim=(-51, 51), aspect="equal")
    ax.axis("off")
    ax.scatter([0], [0], marker="+", s=90, color="white", linewidths=2.6, zorder=3)
    ax.scatter([0], [0], marker="+", s=70, color="#1a1a1a", linewidths=1.2, zorder=4)
    ax.annotate("", xy=(0, 22), xytext=(0, 5),
                arrowprops={"arrowstyle": "-|>", "color": "#1a1a1a", "lw": 1.4, "mutation_scale": 11})
    ax.text(2.5, 20, "toward Cz", color="#1a1a1a", fontsize=9.5, va="center",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.8})
    bar = fig.colorbar(plt.cm.ScalarMappable(Normalize(0, vmax), cmap), ax=ax,
                       orientation="horizontal", fraction=0.05, pad=0.02, aspect=30)
    bar.set_label("Field magnitude (V/m)", color=p.ink, fontsize=10.5)
    bar.ax.tick_params(colors=p.muted, labelcolor=p.ink, labelsize=9.5)
    bar.outline.set_edgecolor(p.muted)
    bar.outline.set_linewidth(0.5)
    save(fig, "example-field-map", theme)


def main():
    data_dir = Path(sys.argv[1]).resolve()
    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans"})
    namespaces, printed = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "m2m_ernie").symlink_to(data_dir / "m2m_ernie")
        (work / "subjects").mkdir()
        (work / "subjects" / "m2m_ernie").symlink_to(data_dir / "m2m_ernie")
        cwd = Path.cwd()
        os.chdir(work)
        try:
            for name, code in examples().items():
                print(f"running {name}", file=sys.stderr)
                namespaces[name], out = run(name, code)
                printed.append(f"== {name}\n{out}")
            surface = gray_matter_map(work / "m2m_ernie")
            for theme, palette in THEMES.items():
                plt.rcParams.update({"text.color": palette.ink})
                draw_angle_sweep(theme, palette, work)
                draw_depth_profile(theme, palette, namespaces["region-and-depth"])
                draw_histogram(theme, palette, namespaces["conductivity-uncertainty"])
                draw_search(theme, palette, namespaces["optimize-placement"])
                draw_field_map(theme, palette, surface)
        finally:
            os.chdir(cwd)
    print("\n".join(printed))


if __name__ == "__main__":
    main()
