"""Batch-level plots and statistics over all batches of a run.

Every function takes stats_by_batch (batch folder -> list of SimulationStats)
and writes its output files to the current working directory (the RUN
directory in the submitted jobs). BATCH_PLOT_ORDER / BATCH_PLOTS are the
registry the submission script offers via --plots.
"""

import os
from typing import Dict, List, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from common import NUM_LAYERS
from plot_scripts.constants import LABEL_MAP, SAND_BATCH_BASENAMES
from plot_scripts.data import SimulationStats


# -------------------------------------------------
# BATCH-LEVEL HELPERS
# -------------------------------------------------
def batch_basename(batch_folder: str) -> str:
    return os.path.basename(os.path.normpath(batch_folder))


def batch_label(batch_folder: str) -> str:
    name = batch_basename(batch_folder)
    return LABEL_MAP.get(name, name)


def ordered_batches(batch_folders):
    """Input order with the 100% sand batch moved last."""
    sand = [b for b in batch_folders if batch_basename(b) in SAND_BATCH_BASENAMES]
    if not sand:
        return list(batch_folders)
    return [b for b in batch_folders if b not in sand] + sand


def collect_layer_series(sims, attribute: str) -> List[List[float]]:
    """Gather a per-simulation per-layer statistic into per-layer lists."""
    series = [[] for _ in range(NUM_LAYERS)]
    for sim in sims:
        values = getattr(sim, attribute)
        if len(values) != NUM_LAYERS:
            continue
        for layer, value in enumerate(values):
            series[layer].append(value)
    return series


def has_layer_data(series: List[List[float]]) -> bool:
    return any(values for values in series)


def global_sgas_range(stats_by_batch) -> Tuple[float, float]:
    """Global SGAS range (with padding) for consistent x-axes across cases."""
    all_values = []
    for sims in stats_by_batch.values():
        for sim in sims:
            all_values += sim.layer_sgas_flow
            all_values += sim.layer_sgas_ip

    if not all_values:
        return 0.0, 1.0

    padding = 0.02
    return min(all_values) - padding, max(all_values) + padding


# -------------------------------------------------
# BATCH-LEVEL PLOTS
# -------------------------------------------------
def plot_flow_vs_ip_box(stats_by_batch: Dict[str, List[SimulationStats]]):
    """Side-by-side Flow vs IP boxplots of total PV-weighted SGAS
    (boxplot_ip_flow.png).
    """
    flow_data = {}
    ip_data = {}
    for batch, sims in stats_by_batch.items():
        flow_data[batch] = [s.total_sgas_flow for s in sims if s.total_sgas_flow is not None]
        ip_data[batch] = [s.total_sgas_ip for s in sims if s.total_sgas_ip is not None]

    order = [b for b in ordered_batches(stats_by_batch) if flow_data[b] or ip_data[b]]
    for batch in stats_by_batch:
        if batch not in order:
            print(f"Skipping {batch} in Flow vs IP boxplot: no data")

    if not order:
        print("No data for Flow vs IP boxplot; skipped")
        return

    x_labels = [batch_label(b) for b in order]

    positions_flow = np.arange(len(order)) * 2.0
    positions_ip = positions_flow + 0.7

    plt.figure(figsize=(12, 6))

    bp1 = plt.boxplot(
        [flow_data[b] or [np.nan] for b in order],
        positions=positions_flow,
        widths=0.6,
        patch_artist=True,
        boxprops=dict(facecolor="moccasin", color="black"),
        medianprops=dict(color="darkgreen", linewidth=2),
        whiskerprops=dict(color="black"),
        capprops=dict(color="black"),
    )

    bp2 = plt.boxplot(
        [ip_data[b] or [np.nan] for b in order],
        positions=positions_ip,
        widths=0.6,
        patch_artist=True,
        boxprops=dict(facecolor="lightblue", color="black"),
        medianprops=dict(color="darkblue", linewidth=2),
        whiskerprops=dict(color="black"),
        capprops=dict(color="black"),
    )

    plt.xticks(positions_flow + 0.35, x_labels, rotation=20, fontsize=20)
    plt.ylabel("PV-weighted SGAS", fontsize=20)
    plt.title("Total Gas Saturation at Breakthrough\nFlow vs Invasion Percolation", fontsize=18)

    plt.legend([bp1["boxes"][0], bp2["boxes"][0]], ["Flow", "IP"])

    plt.tight_layout()
    plt.savefig("boxplot_ip_flow.png", dpi=600)
    plt.close()

    print("Saved: boxplot_ip_flow.png")


def plot_flow_vs_ip_violin(stats_by_batch: Dict[str, List[SimulationStats]]):
    """Side-by-side Flow vs IP violin plots of total PV-weighted SGAS
    (violin_flow_ip.png).
    """
    flow_data = {}
    ip_data = {}
    for batch, sims in stats_by_batch.items():
        flow_data[batch] = [s.total_sgas_flow for s in sims if s.total_sgas_flow is not None]
        ip_data[batch] = [s.total_sgas_ip for s in sims if s.total_sgas_ip is not None]

    order = [
        b for b in ordered_batches(stats_by_batch)
        if flow_data[b] and ip_data[b]
    ]
    for batch in stats_by_batch:
        if batch not in order:
            print(f"Skipping {batch} in Flow vs IP violin plot: needs both Flow and IP data")

    if not order:
        print("No data for Flow vs IP violin plot; skipped")
        return

    x_labels = [batch_label(b) for b in order]

    positions_flow = np.arange(len(order)) * 2.0
    positions_ip = positions_flow + 0.8

    fig, ax1 = plt.subplots(figsize=(12, 6))

    vp1 = ax1.violinplot(
        [flow_data[b] for b in order],
        positions=positions_flow,
        widths=0.7,
        showmeans=True,
        showmedians=True,
        showextrema=False,
    )

    vp2 = ax1.violinplot(
        [ip_data[b] for b in order],
        positions=positions_ip,
        widths=0.7,
        showmeans=True,
        showmedians=True,
        showextrema=False,
    )

    for body in vp1['bodies']:
        body.set_facecolor("moccasin")
        body.set_edgecolor("black")
        body.set_alpha(1)

    vp1['cmeans'].set_color("black")
    vp1['cmedians'].set_color("orange")

    for body in vp2['bodies']:
        body.set_facecolor("lightblue")
        body.set_edgecolor("black")
        body.set_alpha(1)

    vp2['cmeans'].set_color("black")
    vp2['cmedians'].set_color("orange")

    ax1.set_xticks(positions_flow + 0.4)
    ax1.set_xticklabels(x_labels, rotation=20, fontsize=16)

    ax1.set_ylabel("Total Gas Saturation", fontsize=16)
    ax1.tick_params(axis='y', labelsize=16)

    plt.title("Total Gas Saturation at Breakthrough\nFlow vs Invasion Percolation", fontsize=18)

    flow_patch = mpatches.Patch(facecolor="moccasin", edgecolor="black", label="Flow")
    ip_patch = mpatches.Patch(facecolor="lightblue", edgecolor="black", label="IP")

    legend_elements = [
        flow_patch,
        ip_patch,
        Line2D([0], [0], color="black", lw=2, label="Flow/IP Mean"),
        Line2D([0], [0], color="orange", lw=2, label="Flow/IP Median"),
    ]

    ax1.legend(handles=legend_elements)

    plt.tight_layout()
    plt.savefig("violin_flow_ip.png", dpi=600)
    plt.close()

    print("Saved: violin_flow_ip.png")

    print("\nFLOW statistics:")
    for batch in order:
        values = np.array(flow_data[batch])
        if len(values) > 0:
            print(
                f"{batch_label(batch):20s} "
                f"mean = {values.mean():.4f}, "
                f"min = {values.min():.4f}, "
                f"max = {values.max():.4f}"
            )

    print("\nIP statistics:")
    for batch in order:
        values = np.array(ip_data[batch])
        if len(values) > 0:
            print(
                f"{batch_label(batch):20s} "
                f"mean = {values.mean():.4f}, "
                f"min = {values.min():.4f}, "
                f"max = {values.max():.4f}"
            )


def plot_total_sgas_box(stats_by_batch: Dict[str, List[SimulationStats]]):
    """Boxplot of total PV-weighted SGAS at breakthrough per batch (Flow only;
    tot_sgas_at_bt_box.png).
    """
    breakthrough_sgas = {}
    for batch, sims in stats_by_batch.items():
        breakthrough_sgas[batch] = [
            s.total_sgas_flow for s in sims if s.total_sgas_flow is not None
        ]

    order = [b for b in ordered_batches(stats_by_batch) if breakthrough_sgas[b]]
    for batch in stats_by_batch:
        if batch not in order:
            print(f"Skipping {batch} in total SGAS boxplot: no data")

    if not order:
        print("No data for total SGAS boxplot; skipped")
        return

    plt.figure(figsize=(10, 6))
    plt.boxplot(
        [breakthrough_sgas[b] for b in order],
        tick_labels=[batch_label(b) for b in order],
        vert=True,
        patch_artist=True,
        boxprops=dict(facecolor="moccasin", color="black"),
        medianprops=dict(color="darkgreen", linewidth=2),
        whiskerprops=dict(color="black"),
        capprops=dict(color="black"),
        flierprops=dict(marker="o", color="red", alpha=0.5),
    )
    plt.title("Total gas saturation at breakthrough\n", fontsize=20)
    plt.xticks(fontsize=18, rotation=20)
    plt.yticks(fontsize=18)
    plt.tight_layout()
    plt.savefig("tot_sgas_at_bt_box.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved: tot_sgas_at_bt_box.png")

    print("\n=== SGAS min and max at Breakthrough ===")
    for batch in order:
        values = breakthrough_sgas[batch]
        print(f"{batch}: min = {min(values):.6f}, max = {max(values):.6f}")
    print("=======================================")


def plot_invaded_cells_box(stats_by_batch: Dict[str, List[SimulationStats]]):
    """Per-batch horizontal boxplots of invaded cells per layer (Flow vs IP).

    Replaces statistics_invaded_cells_box.py (invaded_cells_box_<batch>.png,
    invaded_cells_stats_<batch>.txt, invaded_cells_<batch>.csv,
    invaded_cells_all_cases.csv).
    """
    rows = []

    for batch in ordered_batches(stats_by_batch):
        sims = stats_by_batch[batch]
        label = batch_label(batch)
        basename = batch_basename(batch)

        layer_invaded_flow = collect_layer_series(sims, "layer_invaded_flow")
        layer_invaded_ip = collect_layer_series(sims, "layer_invaded_ip")

        batch_rows = []
        for layer in range(NUM_LAYERS):
            for val in layer_invaded_flow[layer]:
                batch_rows.append({
                    "Case": label,
                    "Layer": f"L{layer + 1}",
                    "Invaded cells": val,
                    "Method": "Flow",
                })
            for val in layer_invaded_ip[layer]:
                batch_rows.append({
                    "Case": label,
                    "Layer": f"L{layer + 1}",
                    "Invaded cells": val,
                    "Method": "IP",
                })
        rows.extend(batch_rows)

        # ----- CSV (this batch only; never overwritten by other batches) -----
        batch_csv = f"invaded_cells_{basename}.csv"
        pd.DataFrame(batch_rows).to_csv(batch_csv, index=False)
        print(f"Saved: {batch_csv}")

        # ----- STATISTICS TXT (per batch) -----
        filename = f"invaded_cells_stats_{basename}.txt"
        with open(filename, "w") as f:
            f.write(f"Case: {label}\n")
            f.write("=" * 50 + "\n\n")

            for layer in range(NUM_LAYERS):
                flow_vals = layer_invaded_flow[layer]
                ip_vals = layer_invaded_ip[layer]

                f.write(f"Layer {layer + 1}\n")
                f.write("-" * 30 + "\n")

                if flow_vals:
                    f.write("Flow:\n")
                    f.write(f"  Min : {np.min(flow_vals):.2f}\n")
                    f.write(f"  Max : {np.max(flow_vals):.2f}\n")
                    f.write(f"  Mean: {np.mean(flow_vals):.2f}\n")
                else:
                    f.write("Flow: No data\n")

                if ip_vals:
                    f.write("IP:\n")
                    f.write(f"  Min : {np.min(ip_vals):.2f}\n")
                    f.write(f"  Max : {np.max(ip_vals):.2f}\n")
                    f.write(f"  Mean: {np.mean(ip_vals):.2f}\n")
                else:
                    f.write("IP: No data\n")

                f.write("\n")

        print(f"Saved stats: {filename}")

        # ----- FIGURE (per batch) -----
        if not (has_layer_data(layer_invaded_flow) and has_layer_data(layer_invaded_ip)):
            print(
                f"Skipping invaded cells figure for {batch}: "
                f"needs both Flow and IP data"
            )
            continue

        plt.figure(figsize=(7, 8))

        data = []
        positions = []
        for layer in range(NUM_LAYERS):
            data.append(layer_invaded_flow[layer])
            positions.append(layer + 1 - 0.2)

            data.append(layer_invaded_ip[layer])
            positions.append(layer + 1 + 0.2)

        bp = plt.boxplot(
            data,
            positions=positions,
            vert=False,
            widths=0.3,
            patch_artist=True,
            showmeans=True,
        )

        for i, patch in enumerate(bp['boxes']):
            if i % 2 == 0:
                patch.set_facecolor("moccasin")
            else:
                patch.set_facecolor("lightblue")
            patch.set_edgecolor("black")

        for mean in bp['means']:
            mean.set_marker('o')
            mean.set_markerfacecolor('black')
            mean.set_markeredgecolor('black')
            mean.set_markersize(5)

        for median in bp['medians']:
            median.set_color('orange')
            median.set_linewidth(2)

        plt.xlabel("Number of invaded cells", fontsize=16)
        plt.ylabel("Layer", fontsize=16)
        plt.title(label, fontsize=18)

        plt.xticks(fontsize=12)
        plt.yticks(fontsize=14)

        plt.ylim(NUM_LAYERS + 0.5, 0.5)

        layer_ticks = list(range(1, NUM_LAYERS + 1))
        plt.yticks(layer_ticks, layer_ticks)

        plt.grid(True, axis='x', linestyle="--", alpha=0.5)

        flow_patch = mpatches.Patch(facecolor="moccasin", edgecolor="black", label="Flow")
        ip_patch = mpatches.Patch(facecolor="lightblue", edgecolor="black", label="IP")

        plt.legend(handles=[flow_patch, ip_patch], fontsize=12)

        plt.tight_layout()

        figure_filename = f"invaded_cells_box_{basename}.png"
        plt.savefig(figure_filename, dpi=600)
        plt.close()

        print(f"Saved: {figure_filename}")

    # ----- DATAFRAME / CSV (all batches) -----
    df = pd.DataFrame(rows)
    df.to_csv("invaded_cells_all_cases.csv", index=False)

    print("Saved: invaded_cells_all_cases.csv")


def plot_layer_sgas_box(stats_by_batch: Dict[str, List[SimulationStats]]):
    """Per-batch horizontal boxplots of PV-weighted SGAS per layer (Flow vs IP;
    layer_profile_box_<batch>.png, layer_stats_<batch>.txt).
    """
    xmin, xmax = global_sgas_range(stats_by_batch)

    for batch, sims in stats_by_batch.items():
        label = batch_label(batch)
        basename = batch_basename(batch)

        layer_sgas_flow = collect_layer_series(sims, "layer_sgas_flow")
        layer_sgas_ip = collect_layer_series(sims, "layer_sgas_ip")

        # ----- STATISTICS TXT (per batch) -----
        filename = f"layer_stats_{basename}.txt"
        with open(filename, "w") as f:
            f.write(f"Case: {label}\n")
            f.write("=" * 50 + "\n\n")

            for layer in range(NUM_LAYERS):
                flow_vals = layer_sgas_flow[layer]
                ip_vals = layer_sgas_ip[layer]

                f.write(f"Layer {layer + 1}\n")
                f.write("-" * 30 + "\n")

                if flow_vals:
                    f.write("Flow:\n")
                    f.write(f"  Min : {np.min(flow_vals):.6f}\n")
                    f.write(f"  Max : {np.max(flow_vals):.6f}\n")
                    f.write(f"  Mean: {np.mean(flow_vals):.6f}\n")
                else:
                    f.write("Flow: No data\n")

                if ip_vals:
                    f.write("IP:\n")
                    f.write(f"  Min : {np.min(ip_vals):.6f}\n")
                    f.write(f"  Max : {np.max(ip_vals):.6f}\n")
                    f.write(f"  Mean: {np.mean(ip_vals):.6f}\n")
                else:
                    f.write("IP: No data\n")

                f.write("\n")

        print(f"Saved stats: {filename}")

        # ----- FIGURE (per batch) -----
        if not (has_layer_data(layer_sgas_flow) and has_layer_data(layer_sgas_ip)):
            print(
                f"Skipping layer SGAS figure for {batch}: "
                f"needs both Flow and IP data"
            )
            continue

        plt.figure(figsize=(6, 8))

        data = []
        positions = []
        for layer in range(NUM_LAYERS):
            data.append(layer_sgas_flow[layer])
            positions.append(layer + 1 - 0.2)

            data.append(layer_sgas_ip[layer])
            positions.append(layer + 1 + 0.2)

        bp = plt.boxplot(
            data,
            positions=positions,
            vert=False,
            widths=0.3,
            patch_artist=True,
            showmeans=True,
        )

        for i, patch in enumerate(bp['boxes']):
            if i % 2 == 0:
                patch.set_facecolor("moccasin")
            else:
                patch.set_facecolor("lightblue")
            patch.set_edgecolor("black")

        for mean in bp['means']:
            mean.set_marker('o')
            mean.set_markerfacecolor('black')
            mean.set_markeredgecolor('black')
            mean.set_markersize(5)

        for median in bp['medians']:
            median.set_color('orange')
            median.set_linewidth(2)

        plt.xlabel("Gas saturation", fontsize=16)
        plt.ylabel("No. of Layer", fontsize=16)
        plt.title(label, fontsize=18)

        plt.xticks(fontsize=12)
        plt.yticks(fontsize=14)

        plt.xlim(xmin, xmax)
        plt.ylim(NUM_LAYERS + 0.5, 0.5)

        layer_ticks = list(range(1, NUM_LAYERS + 1))
        plt.yticks(layer_ticks, layer_ticks, fontsize=14)

        plt.grid(True, axis='x', linestyle="--", alpha=0.5)

        flow_patch = mpatches.Patch(facecolor="moccasin", edgecolor="black", label="Flow")
        ip_patch = mpatches.Patch(facecolor="lightblue", edgecolor="black", label="IP")

        mean_handle = Line2D([0], [0], marker='o', color="black", linestyle='None',
                             label='Flow/IP Mean')
        median_handle = Line2D([0], [0], color='orange', lw=2, label='Flow/IP Median')

        plt.legend(handles=[flow_patch, ip_patch, mean_handle, median_handle], fontsize=12)

        plt.tight_layout()

        filename = f"layer_profile_box_{basename}.png"
        plt.savefig(filename, dpi=600)
        plt.close()

        print(f"Saved: {filename}")


def plot_layer_sgas_profile(stats_by_batch: Dict[str, List[SimulationStats]]):
    """Per-batch line plots of mean PV-weighted SGAS per layer (Flow vs IP;
    layer_profile_<batch>.png).
    """
    xmin, xmax = global_sgas_range(stats_by_batch)

    for batch, sims in stats_by_batch.items():
        label = batch_label(batch)
        basename = batch_basename(batch)

        layer_sgas_flow = collect_layer_series(sims, "layer_sgas_flow")
        layer_sgas_ip = collect_layer_series(sims, "layer_sgas_ip")

        if not (has_layer_data(layer_sgas_flow) and has_layer_data(layer_sgas_ip)):
            print(
                f"Skipping layer SGAS profile for {batch}: "
                f"needs both Flow and IP data"
            )
            continue

        flow_means = [np.mean(vals) if vals else 0.0 for vals in layer_sgas_flow]
        ip_means = [np.mean(vals) if vals else 0.0 for vals in layer_sgas_ip]

        layers = list(range(1, NUM_LAYERS + 1))

        plt.figure(figsize=(6, 8))

        plt.plot(flow_means, layers, marker='o', label="Flow")
        plt.plot(ip_means, layers, marker='s', label="IP")

        plt.xlabel("Mean SGAS", fontsize=14)
        plt.ylabel("Layer", fontsize=14)
        plt.title(label, fontsize=16)

        plt.xlim(xmin, xmax)
        plt.ylim(NUM_LAYERS, 1)

        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()

        plt.tight_layout()

        filename = f"layer_profile_{basename}.png"
        plt.savefig(filename, dpi=600)
        plt.close()

        print(f"Saved: {filename}")


def print_sgas_diagnostics(stats_by_batch: Dict[str, List[SimulationStats]]):
    """Print per-simulation porosity/SGAS averages."""
    for batch in ordered_batches(stats_by_batch):
        sims = stats_by_batch[batch]
        for sim in sims:
            if (sim.porosity_average is None
                    and sim.sgas_flow_average is None
                    and sim.sgas_ip_average is None):
                continue
            print(f"{sim.folder}")
            print("Porosity Average:", sim.porosity_average)
            print("SGAS Average:", sim.sgas_flow_average)
            print("SGAS_IP Average:", sim.sgas_ip_average)


def write_sgas_summary(stats_by_batch: Dict[str, List[SimulationStats]]):
    """SGAS summary statistics per case and pooled over all cases.

    Writes sgas_stats_<batch>.txt (one file per case) and sgas_stats_all.txt
    (all cases pooled): Min/Max/Mean/Std of the total PV-weighted SGAS at
    breakthrough, separately for Flow and IP — the same quantity as in the
    cross-batch box/violin plots, and in the same case order.
    """
    def write_stats(f, values, prefix):
        f.write(f"{prefix}: n={len(values)}\n")
        if values:
            f.write(f"  Min : {np.min(values):.6f}\n")
            f.write(f"  Max : {np.max(values):.6f}\n")
            f.write(f"  Mean: {np.mean(values):.6f}\n")
            f.write(f"  Std : {np.std(values):.6f}\n")
        else:
            f.write("  No data\n")

    all_flow = []
    all_ip = []

    for batch in ordered_batches(stats_by_batch):
        sims = stats_by_batch[batch]
        flow = [s.total_sgas_flow for s in sims if s.total_sgas_flow is not None]
        ip = [s.total_sgas_ip for s in sims if s.total_sgas_ip is not None]
        all_flow.extend(flow)
        all_ip.extend(ip)

        filename = f"sgas_stats_{batch_basename(batch)}.txt"
        with open(filename, "w") as f:
            f.write(f"Case: {batch_label(batch)}\n")
            f.write("Total PV-weighted SGAS at breakthrough\n")
            f.write("=" * 50 + "\n\n")
            write_stats(f, flow, "Flow")
            f.write("\n")
            write_stats(f, ip, "IP")
        print(f"Saved stats: {filename}")

    with open("sgas_stats_all.txt", "w") as f:
        f.write("All cases pooled\n")
        f.write("Total PV-weighted SGAS at breakthrough\n")
        f.write("=" * 50 + "\n\n")
        write_stats(f, all_flow, "Flow")
        f.write("\n")
        write_stats(f, all_ip, "IP")
    print("Saved stats: sgas_stats_all.txt")




# Deterministic execution order for the batch-level plots.
BATCH_PLOT_ORDER = (
    "box",
    "violin",
    "total-box",
    "invaded-box",
    "layer-box",
    "layer-profile",
    "diagnostics",
    "sgas-summary",
)

BATCH_PLOTS = {
    "box": plot_flow_vs_ip_box,
    "violin": plot_flow_vs_ip_violin,
    "total-box": plot_total_sgas_box,
    "invaded-box": plot_invaded_cells_box,
    "layer-box": plot_layer_sgas_box,
    "layer-profile": plot_layer_sgas_profile,
    "diagnostics": print_sgas_diagnostics,
    "sgas-summary": write_sgas_summary,
}

