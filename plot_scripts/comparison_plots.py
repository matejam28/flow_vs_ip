"""Pairwise flow-saturation comparisons between discussion cases.

One figure per layer for each requested pair of cases, in the style of
the per-simulation slice plots (plot_scripts.simulation_plots) but showing
only the flow result of the two cases side by side:

    <A> | signed difference (A - B) | <B>

Each flow panel shows the SGAS field at the case's breakthrough, masked
below the tolerance like the slice plots, with the facies overlay and
contour lines when a geon_data.npz is available. The two flow panels
share one colour axis (the min/max over both fields), so they are
directly comparable; the difference panel uses a symmetric diverging
colour axis around zero and is masked where neither case is invaded
(there is nothing to compare there). Figures are written as

    comparison_<A>_vs_<B>_layer_<L>.png

into the run directory (a batch group passes a prefix, naming its
figures comparison_<prefix><A>_vs_<B>_layer_<L>.png, and labels the
titles with its group). A case whose flow breakthrough cannot be loaded
is skipped with a warning, so the remaining pairs still get rendered.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.ticker import FormatStrFormatter
from resdata.grid import ResdataRegion

from common import NUM_LAYERS
from plot_scripts.data import load_simulation_data
from plot_scripts.simulation_plots import get_contour_lines, overlay_contour_lines


def flow_slice(grid, sgas_kw, layer):
    """SGAS of one layer as an (nx, ny) array (the slice plots' layout)."""
    region = ResdataRegion(grid, False)
    region.select_kslice(layer, layer)
    nx, ny, _, _ = grid.get_dims()
    sl = np.zeros(shape=(nx, ny))
    for ai in region.get_active_list():
        i, j, _ = grid.get_ijk(active_index=ai)
        sl[i, j] = sgas_kw[ai]
    return sl


def _render_pair_figure(run_dir, a, b, step_a, step_b, sa, sb, facies,
                        layer, tolerance, prefix, group_label):
    """Draw and save the three-panel comparison figure for one layer."""
    mask_a = sa < tolerance
    mask_b = sb < tolerance
    ma = np.ma.masked_where(mask_a, sa)
    mb = np.ma.masked_where(mask_b, sb)

    # One shared colour axis for both flow panels: the min/max over the
    # invaded cells of the two fields.
    vals = np.concatenate([ma.compressed(), mb.compressed()])
    if vals.size:
        vmin, vmax = float(vals.min()), float(vals.max())
    else:
        vmin, vmax = 0.0, 1.0
    if vmax <= vmin:
        vmax = vmin + 1e-9

    # Signed difference, masked where neither case is invaded; symmetric
    # diverging axis around zero.
    diff = np.ma.masked_where(mask_a & mask_b, sa - sb)
    dmax = float(np.abs(diff).max()) if diff.count() else 0.0
    dmax = max(dmax, 1e-9)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    im0 = axes[0].imshow(ma, origin="lower", aspect="auto", cmap="plasma",
                         vmin=vmin, vmax=vmax)
    axes[0].set_title(f"{a} (breakthrough step {step_a})")
    cbar0 = plt.colorbar(im0, ax=axes[0])
    cbar0.ax.yaxis.set_major_formatter(FormatStrFormatter("%.3g"))
    cbar0.set_label("SGAS")

    im1 = axes[1].imshow(diff, origin="lower", aspect="auto", cmap="RdBu_r",
                         vmin=-dmax, vmax=dmax)
    axes[1].set_title(f"Difference ({a} - {b})")
    cbar1 = plt.colorbar(im1, ax=axes[1])
    cbar1.ax.yaxis.set_major_formatter(FormatStrFormatter("%.3g"))
    cbar1.set_label("SGAS difference")

    im2 = axes[2].imshow(mb, origin="lower", aspect="auto", cmap="plasma",
                         vmin=vmin, vmax=vmax)
    axes[2].set_title(f"{b} (breakthrough step {step_b})")
    cbar2 = plt.colorbar(im2, ax=axes[2])
    cbar2.ax.yaxis.set_major_formatter(FormatStrFormatter("%.3g"))
    cbar2.set_label("SGAS")

    if facies is not None:
        facies_slice = facies[0][layer, :, :].T
        lines = get_contour_lines(facies_slice)
        overlay_cmap = ListedColormap([(0, 0, 0, 0), (0.8, 0.8, 0.8, 1)])
        for ax in axes:
            ax.imshow(facies_slice, origin="lower", interpolation="nearest",
                      cmap=overlay_cmap, alpha=0.35)
            overlay_contour_lines(ax, lines, color="black", linewidth=1.0)

    fig.suptitle(f"Flow comparison: {a} vs {b}, layer {layer}"
                 + (f" ({group_label})" if group_label else ""), fontsize=16)
    plt.tight_layout()
    out_path = os.path.join(
        str(run_dir), f"comparison_{prefix}{a}_vs_{b}_layer_{layer}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_flow_comparison(run_dir, cases, pairs, tolerance, prefix="",
                         group_label=""):
    """Render the pairwise flow-comparison figures into run_dir.

    cases maps the case name to its simulation folder; pairs is a list of
    (A, B) name tuples. prefix is prepended to the file names (e.g. a
    batch group's "<geology>-r<i>_"), and group_label, when given, is
    appended to the figure titles; both default to the discussion set's
    plain naming. Returns the number of rendered figures.
    """
    data = {}
    for name, folder in cases.items():
        try:
            sim = load_simulation_data(str(folder), tolerance)
        except Exception as e:  # noqa: BLE001 - skip broken cases
            print(f"WARNING: could not load {folder} ({e}); skipping {name}")
            continue
        if sim.sgas_flow is None or sim.breakthrough_step is None:
            print(f"WARNING: no flow breakthrough in {folder}; skipping {name}")
            continue
        data[name] = sim

    rendered = 0
    for a, b in pairs:
        if a not in data or b not in data:
            print(f"WARNING: skipping {a} vs {b} (missing case data)")
            continue
        da, db = data[a], data[b]
        facies = da.facies if da.facies is not None else db.facies
        for layer in range(NUM_LAYERS):
            sa = flow_slice(da.grid, da.sgas_flow, layer)
            sb = flow_slice(db.grid, db.sgas_flow, layer)
            _render_pair_figure(run_dir, a, b, da.breakthrough_step,
                                db.breakthrough_step, sa, sb, facies,
                                layer, tolerance, prefix, group_label)
            rendered += 1
        print(f"Rendered {a} vs {b}: {NUM_LAYERS} layer figures")

    return rendered
