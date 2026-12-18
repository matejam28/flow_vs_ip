"""Whole-pipeline submission: flow -> invasion percolation -> plots.

Usage (from the repository root, where config.yaml lives):
    python3 submit_all.py [CONFIG] [--plots LIST] [--tolerance X]

    CONFIG defaults to ./config.yaml (the same file submit_runs.py reads).
    Creates the RUN directory, then submits all three stages as one SLURM
    dependency chain, so the pipeline runs unattended:

      flow array jobs, one per batch (no dependencies)
        -> invasion percolation array per batch,
           --dependency=afterany:<its batch's flow job>
        -> plots stage:
             per-simulation plot arrays, chained to their batch's IP job
             stats array job, chained to all IP jobs
             one job per batch-level plot, chained to the stats job

    afterany everywhere: a failed task skips its part of the downstream
    stages (the plots stage skips batches without a stats file with a
    warning) instead of blocking the whole chain. The submitted job ids
    and their dependencies are printed and written to
    RUN-*/job-graph.txt.

    The individual stage scripts remain usable for partial re-runs (see
    README.md); this script is for fresh full pipelines only.
"""

import argparse
from pathlib import Path

import submit_invasion_percolation
import submit_plots
import submit_runs
from plot_scripts.constants import DEFAULT_TOLERANCE
from submit_plots import ALL_PLOT_NAMES, parse_plot_selection


def submit_pipeline(config_path: Path, selected: frozenset, tolerance: float):
    """Submit the whole pipeline; returns (run_dir, flow_ids, ip_ids, plot_ids)."""
    repo_root = Path(__file__).resolve().parent

    config, run_dir = submit_runs.create_run(config_path, repo_root)

    flow_ids = submit_runs.submit_flow_arrays(config, run_dir, repo_root)

    ip_ids = submit_invasion_percolation.submit_run(
        run_dir, dependencies=flow_ids
    )

    plot_ids = submit_plots.submit_run(
        str(run_dir), selected, tolerance, dependencies=ip_ids
    )

    write_job_graph(run_dir, config_path, selected, tolerance,
                    flow_ids, ip_ids, plot_ids)

    return run_dir, flow_ids, ip_ids, plot_ids


def write_job_graph(run_dir: Path, config_path: Path, selected: frozenset,
                    tolerance: float, flow_ids, ip_ids, plot_ids):
    """Print and store the submitted job ids and their dependencies."""
    stats_id = plot_ids.get("plots-stats")
    all_ip = ":".join(str(job_id) for job_id in ip_ids.values())

    lines = [
        "Job graph (submitted by submit_all.py)",
        f"Run directory: {run_dir}",
        f"Config: {config_path}",
        f"Tolerance: {tolerance}",
        f"Selected plots: {','.join(sorted(selected))}",
        "",
        "Flow simulations (array jobs; no dependencies):",
    ]
    lines += [f"  {name}: {job_id}" for name, job_id in flow_ids.items()]

    lines += ["", "Invasion percolation (after the batch's flow job, afterany):"]
    lines += [
        f"  {name}-ip: {job_id} (afterany: {flow_ids[name]})"
        for name, job_id in ip_ids.items()
    ]

    lines += ["", "Plots:"]
    if stats_id is not None:
        lines.append(f"  plots-stats: {stats_id} (afterany: {all_ip})")
    lines += [
        f"  {name}-plots: {plot_ids[f'{name}-plots']} "
        f"(after the batch's IP job, afterany)"
        for name in ip_ids
        if f"{name}-plots" in plot_ids
    ]
    lines += [
        f"  {name}: {job_id} (after the stats job, afterany)"
        for name, job_id in plot_ids.items()
        if name.startswith("plots-") and name != "plots-stats"
    ]

    text = "\n".join(lines)
    print()
    print(text)

    graph_path = run_dir / "job-graph.txt"
    with open(graph_path, "w") as f:
        f.write(text + "\n")
    print(f"Saved job graph: {graph_path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "config",
        nargs="?",
        default="config.yaml",
        metavar="CONFIG",
        help="config file (default: ./config.yaml)",
    )
    parser.add_argument(
        "--plots",
        default="all",
        metavar="LIST",
        help=(
            "comma-separated plots to generate in the plots stage "
            f"(default: all). Choices: {', '.join(sorted(ALL_PLOT_NAMES))}, all"
        ),
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help=f"SGAS threshold treated as invaded (default: {DEFAULT_TOLERANCE})",
    )
    args = parser.parse_args()

    selected = parse_plot_selection(args.plots, parser)

    if args.tolerance <= 0:
        parser.error("--tolerance must be positive")

    submit_pipeline(Path(args.config), selected, args.tolerance)


if __name__ == "__main__":
    main()
