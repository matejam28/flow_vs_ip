"""Per-simulation figures: the slice comparison and the 3D plume view,
plus process_simulation, the one-call worker routine that loads a
simulation, computes its statistics, and draws the selected figures.
"""

import os
import traceback

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.ticker import FormatStrFormatter
from resdata.grid import ResdataRegion
from skimage.measure import marching_cubes
from tqdm import tqdm

from common import NUM_LAYERS, TOP_LAYER_INDEX
from plot_scripts.constants import IP_LAMBDA, IP_PT
from plot_scripts.data import (
    SimulationData,
    collect_statistics,
    get_jval,
    invasion_max_pc,
    load_simulation_data,
)

SIMULATION_PLOTS = frozenset({"slice", "3d"})


# -------------------------------------------------
# IP SGAS ESTIMATE (used by the per-simulation plots)
# -------------------------------------------------
def sgas_from_jval(jval: float, pt: float = IP_PT, lambda_: float = IP_LAMBDA) -> float:
    """Invert a J-value into a gas saturation (Brooks-Corey style)."""
    return 1 - ((jval / pt) ** (-1 / lambda_))


def compute_sgas_ip_kw(data: SimulationData):
    """SGAS estimate per invaded cell from the IP log.

    Every invaded cell gets the saturation corresponding to the maximum
    (breakthrough) capillary pressure of the invasion path. NOTE: the bar->Pa
    conversion of the logged pc was flagged as uncertain in the original
    scripts; it is kept as-is for output parity.
    """
    grid = data.grid
    max_pc = invasion_max_pc(data.invasion_records)

    nx, ny, nz, _ = grid.get_dims()
    sgas_ip = np.zeros(shape=(nx, ny, nz))
    for i, j, k, _ in data.invasion_records:
        ai = grid.get_active_index(ijk=(i, j, k))
        jval = get_jval(max_pc, data.poro[ai], data.perm[ai])
        sgas_ip[i, j, k] = sgas_from_jval(jval)

    return grid.create_kw(sgas_ip, "SGAS_IP", pack=True)


def kw_to_nparray(kw, grid, region) -> np.ndarray:
    """Expand a keyword packed by active index into a full (nx, ny, nz) array."""
    active_cells = region.get_active_list()

    nx, ny, nz, _ = grid.get_dims()
    result = np.zeros(shape=(nx, ny, nz))
    for ai in active_cells:
        i, j, k = grid.get_ijk(active_index=ai)
        result[i, j, k] = kw[ai]

    return result


# -------------------------------------------------
# PER-SIMULATION PLOTS
# -------------------------------------------------
def get_contour_lines(im: np.ndarray):
    """Contour segments between cells of different facies."""
    lines = []

    diff_v = im[:, 1:] != im[:, :-1]
    ys, xs = np.where(diff_v)
    for y, x in zip(ys, xs):
        lines.append(([x + 0.5, x + 0.5], [y - 0.5, y + 0.5]))

    diff_h = im[1:, :] != im[:-1, :]
    ys, xs = np.where(diff_h)
    for y, x in zip(ys, xs):
        lines.append(([x - 0.5, x + 0.5], [y + 0.5, y + 0.5]))
    return lines


def overlay_contour_lines(ax, lines, color="black", linewidth=1.0):
    for line in lines:
        ax.plot(line[0], line[1], color=color, linewidth=linewidth)


def plot_slice_comparison(data: SimulationData, sgas_ip_kw, tolerance: float):
    """Per-layer 3-panel comparison Flow | Intersection | IP (slice_<layer>.png)."""
    if data.facies is None:
        tqdm.write(
            f"WARNING: Could not find geon datafile in {data.folder}. "
            f"Proceeding without drawing contour lines"
        )

    for layer in range(NUM_LAYERS):
        slice_region = ResdataRegion(data.grid, False)
        slice_region.select_kslice(layer, layer)

        facies_slice = None
        if data.facies is not None:
            facies_slice = data.facies[0][layer, :, :].T

        nx, ny, _, _ = data.grid.get_dims()
        sgas_ip_slice = np.zeros(shape=(nx, ny))
        sgas_flow_slice = np.zeros(shape=(nx, ny))
        for ai in slice_region.get_active_list():
            i, j, _ = data.grid.get_ijk(active_index=ai)
            sgas_ip_slice[i, j] = sgas_ip_kw[ai]
            sgas_flow_slice[i, j] = data.sgas_flow[ai]

        masked_sgas_ip_slice = np.ma.masked_where(
            sgas_ip_slice < tolerance, sgas_ip_slice)
        masked_sgas_flow_slice = np.ma.masked_where(
            sgas_flow_slice < tolerance, sgas_flow_slice)
        intersection = np.logical_and(masked_sgas_ip_slice, masked_sgas_flow_slice)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        im0 = axes[0].imshow(masked_sgas_flow_slice, origin="lower", aspect="auto", cmap="plasma")
        axes[0].set_title("Flow")
        cbar0 = plt.colorbar(im0, ax=axes[0])
        cbar0.ax.yaxis.set_major_formatter(FormatStrFormatter("%.3g"))

        intersection_plot = np.ma.masked_where(~intersection, intersection)
        cmap_intersection = plt.cm.Reds.copy()
        cmap_intersection.set_bad(color="white")
        im1 = axes[1].imshow(intersection_plot, origin="lower", aspect="auto", cmap=cmap_intersection)
        axes[1].set_title("Intersection")
        cbar1 = plt.colorbar(im1, ax=axes[1])
        cbar1.ax.yaxis.set_major_formatter(FormatStrFormatter("%.3g"))

        im3 = axes[2].imshow(masked_sgas_ip_slice, origin="lower", aspect="auto", cmap="viridis")
        axes[2].set_title("IP")
        cbar3 = plt.colorbar(im3, ax=axes[2])
        cbar3.ax.yaxis.set_major_formatter(FormatStrFormatter("%.3g"))

        if facies_slice is not None:
            lines = get_contour_lines(facies_slice)
            for ax in axes:
                cmap = ListedColormap([(0, 0, 0, 0), (0.8, 0.8, 0.8, 1)])
                ax.imshow(facies_slice, origin="lower", interpolation="nearest",
                          cmap=cmap, alpha=0.35)
                overlay_contour_lines(ax, lines, color="black", linewidth=1.0)

        fig.suptitle(f"Simulation {data.folder}, layer {layer}", fontsize=16)
        plt.tight_layout()
        file_path = os.path.join(data.folder, f"slice_{layer}.png")
        plt.savefig(file_path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_3d_comparison(data: SimulationData, sgas_ip_kw, tolerance: float):
    """3D gas plume comparison (Flow | IP) for four azimuths.

    Saves comparison_view<1-4>.png into the simulation folder.
    """
    grid = data.grid

    region = ResdataRegion(grid, False)
    region.select_kslice(TOP_LAYER_INDEX, TOP_LAYER_INDEX + NUM_LAYERS - 1)
    sgas_ip = kw_to_nparray(sgas_ip_kw, grid, region)
    region.select_more(data.sgas_flow, tolerance, intersect=True)
    sgas_flow = kw_to_nparray(data.sgas_flow, grid, region)

    breakthrough_cell_flow = data.breakthrough_cell_flow.ijk
    breakthrough_cell_ip = data.invasion_records[-1][:3]

    comparison_prefix = os.path.join(data.folder, "comparison")
    draw_3d_comparison(
        sgas_ip, sgas_flow, breakthrough_cell_ip, breakthrough_cell_flow,
        comparison_prefix,
    )


def draw_3d_comparison(sgas_ip, sgas_flow, breakthrough_cell_ip,
                       breakthrough_cell_flow, filename_prefix="comparison"):
    """Render the 3D Flow and IP plumes side by side for four azimuth angles."""
    levels = [0.6, 0.3, 0.1]
    alphas = [0.9, 0.5, 0.25]

    cmap_ip = cm.Reds
    cmap_flow = cm.Blues

    norm_ip = Normalize(vmin=np.min(sgas_ip), vmax=np.max(sgas_ip))
    norm_flow = Normalize(vmin=np.min(sgas_flow), vmax=np.max(sgas_flow))

    ip_meshes = [marching_cubes(sgas_ip, level=frac * np.max(sgas_ip)) for frac in levels]
    flow_meshes = [marching_cubes(sgas_flow, level=frac * np.max(sgas_flow)) for frac in levels]

    def draw_meshes(ax, meshes, cmap, alphas):
        for (verts, faces, _, _), a in zip(meshes, alphas):
            ax.plot_trisurf(verts[:, 0], verts[:, 1], faces, verts[:, 2],
                            cmap=cmap, lw=0, alpha=a)

    azimuths = [45, 135, 225, 315]

    for idx, az in enumerate(azimuths, start=1):
        fig = plt.figure(figsize=(20, 10))
        gs = fig.add_gridspec(1, 2)

        ax_ip = fig.add_subplot(gs[0, 1], projection="3d")
        ax_flow = fig.add_subplot(gs[0, 0], projection="3d")

        draw_meshes(ax_ip, ip_meshes, cmap_ip, alphas)
        draw_meshes(ax_flow, flow_meshes, cmap_flow, alphas)

        ax_ip.set_title("IP")
        ax_flow.set_title("Flow")

        for ax in [ax_ip, ax_flow]:
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            nx, ny, nz = sgas_ip.shape
            ax.set_box_aspect((nx, ny, nz * 5))
            ax.invert_zaxis()
            ax.view_init(elev=25, azim=az)

            ax.zaxis.set_tick_params(labelright=True, labelleft=False)
            ax.xaxis.set_tick_params(direction='out', pad=6)
            ax.yaxis.set_tick_params(direction='out', pad=6)
            ax.zaxis.set_tick_params()

        ax_flow.zaxis.set_tick_params(direction='out', pad=6)

        ax_ip.scatter(*breakthrough_cell_ip, color="white", s=150, marker="v",
                      edgecolors="black", linewidths=1, zorder=10000000000)
        ax_flow.scatter(*breakthrough_cell_flow, color="white", s=150, marker="v",
                        edgecolors="black", linewidths=1, zorder=10000000000)

        sm_ip = cm.ScalarMappable(norm=norm_ip, cmap=cmap_ip)
        sm_flow = cm.ScalarMappable(norm=norm_flow, cmap=cmap_flow)

        cbar_ax_ip = fig.add_axes([0.90, 0.1, 0.015, 0.8])
        cbar1 = fig.colorbar(sm_ip, cax=cbar_ax_ip)
        cbar1.set_label("Gas concentration (IP)")

        cbar_ax_flow = fig.add_axes([0.95, 0.1, 0.015, 0.8])
        cbar2 = fig.colorbar(sm_flow, cax=cbar_ax_flow)
        cbar2.set_label("Gas concentration (Flow)")

        plt.subplots_adjust(left=0.05, right=0.90, bottom=0.05, top=0.95, wspace=0.1)

        filename = f"{filename_prefix}_view{idx}.png"
        plt.savefig(filename, dpi=300)
        plt.close(fig)


def process_simulation(simulation_folder: str, tolerance: float, sim_plots: frozenset):
    """Worker job: load one simulation, compute statistics, draw per-sim plots.

    Statistics are computed first so that a failure while generating the
    per-simulation figures does not lose the simulation's statistics for the
    batch-level plots.
    """
    data = load_simulation_data(simulation_folder, tolerance)
    stats = collect_statistics(data, tolerance)

    if sim_plots:
        if data.sgas_flow is None or data.invasion_records is None:
            tqdm.write(
                f"⚠️  Skipping per-simulation plots for {simulation_folder}: "
                f"missing flow breakthrough or IP log"
            )
        else:
            try:
                sgas_ip_kw = compute_sgas_ip_kw(data)
                if "slice" in sim_plots:
                    plot_slice_comparison(data, sgas_ip_kw, tolerance)
                if "3d" in sim_plots:
                    plot_3d_comparison(data, sgas_ip_kw, tolerance)
            except Exception as e:
                tqdm.write(f"❌ Per-simulation plots failed for {simulation_folder}: ({e})")
                traceback.print_exc()

    return stats


