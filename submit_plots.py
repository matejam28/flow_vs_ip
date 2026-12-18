"""Plotting/statistics stage: SLURM submission and worker driver.

The plotting library lives in plot_scripts/ (data loading and statistics in
plot_scripts.data, the per-simulation figures in plot_scripts.simulation_plots,
the batch-level plots in plot_scripts.batch_plots); this script drives it.

Per-simulation plots (one SLURM array task per simulation folder, run
single-threaded on one core; output files are written into the simulation
folder):
    slice           -- 3-panel layer comparison Flow | Intersection | IP
                       (slice_<layer>.png)
    3d             -- 3D plume comparison from four azimuths
                       (comparison_view<1-4>.png)

Batch-level plots and statistics (one single-core job per selected plot,
rendered from the stats_BATCH-<name>.json files; output files are written
to the current working directory, i.e. the RUN directory):
    box            -- Flow vs IP boxplot of total PV-weighted SGAS
                       (boxplot_ip_flow.png)
    violin         -- Flow vs IP violin plot of total PV-weighted SGAS
                       (violin_flow_ip.png)
    total-box      -- Total SGAS at breakthrough per batch
                       (tot_sgas_at_bt_box.png)
    invaded-box    -- Invaded cells per layer per batch
                       (invaded_cells_box_<batch>.png,
                        invaded_cells_stats_<batch>.txt,
                        invaded_cells_<batch>.csv,
                        invaded_cells_all_cases.csv)
    layer-box      -- PV-weighted SGAS per layer per batch
                       (layer_profile_box_<batch>.png,
                        layer_stats_<batch>.txt)
    layer-profile  -- Mean SGAS per layer per batch
                       (layer_profile_<batch>.png)
    diagnostics    -- Per-simulation printed diagnostics (porosity / SGAS
                       averages)
    sgas-summary  -- Min/Max/Mean/Std of the total PV-weighted SGAS at
                       breakthrough, per case and pooled over all cases
                       (sgas_stats_<batch>.txt, sgas_stats_all.txt)

Usage (submission mode; from anywhere):
    python submit_plots.py RUN_DIR [--plots LIST] [--tolerance X]

    Reads RUN_DIR/config.yaml (the copy written by submit_runs.py) and
    submits, for every experiment BATCH-<name>:
      - one SLURM array job whose tasks generate the per-simulation plots
        for SIMULATION-<i> (logs: BATCH-<name>/SIMULATION-<i>/plots.log),
        and
      - one stats array job whose tasks compute one batch's per-simulation
        statistics (including the flow and IP run timings, read from the
        simulations' out.log and timing.json) and store them as
        RUN_DIR/stats_BATCH-<name>.json
        (logs: RUN_DIR/stats-<task>.log), and
      - one single-core job per selected batch-level plot, chained to the
        stats job with --dependency, which renders the plot from the
        stats BATCH-<name>.json files (logs: RUN_DIR/plots-<name>.log).
    All jobs are submitted at the same time; the batch-level plot jobs
    start automatically once the stats job has finished. Run this stage
    after the flow simulations and the invasion percolation runs have
    finished.

Worker modes (what the submitted jobs run; also usable manually, e.g. to
redo a single realization, one batch's statistics, or to re-run plots):
    python submit_plots.py --simulation SIMULATION-3 [--plots slice,3d]
    python submit_plots.py --stats-stage BATCH-<name>
    python submit_plots.py --batch-stage RUN_DIR [--plots box,violin]
"""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from tqdm import tqdm

from common import load_config, parse_experiments, submit_job, source_and_call
from plot_scripts.batch_plots import BATCH_PLOTS, BATCH_PLOT_ORDER
from plot_scripts.constants import DEFAULT_TOLERANCE
from plot_scripts.data import (
    load_stats_json,
    read_flow_time,
    read_ip_time,
    sim_to_json,
)
from plot_scripts.simulation_plots import SIMULATION_PLOTS, process_simulation


ALL_PLOT_NAMES = SIMULATION_PLOTS | frozenset(BATCH_PLOTS)


def parse_plot_selection(value: str, parser: argparse.ArgumentParser) -> frozenset:
    if value == "all":
        return frozenset(ALL_PLOT_NAMES)

    names = frozenset(name.strip() for name in value.split(",") if name.strip())
    if not names:
        parser.error("--plots must not be empty")

    unknown = names - ALL_PLOT_NAMES
    if unknown:
        parser.error(
            f"Unknown plots: {', '.join(sorted(unknown))}. "
            f"Available: {', '.join(sorted(ALL_PLOT_NAMES))}, all"
        )
    return names


def discover_batches(batch_folders):
    """Map each batch folder to its simulation folders (skips non-folders)."""
    batches = {}
    for batch_folder in batch_folders:
        if not os.path.isdir(batch_folder):
            print(f"Skipping {batch_folder}: Not a folder")
            continue

        simulation_folders = [
            os.path.join(batch_folder, entry)
            for entry in os.listdir(batch_folder)
            if os.path.isdir(os.path.join(batch_folder, entry))
        ]

        if not simulation_folders:
            print(f"Warning: no simulation folders found in {batch_folder}")

        batches[batch_folder] = simulation_folders
    return batches


# -------------------------------------------------
# SLURM SUBMISSION / WORKER DRIVER
# -------------------------------------------------
# Resource request for the submitted jobs (edit to taste): one core,
# single-threaded.
TIME_LIMIT = "2:00:00"


def run_simulation_worker(simulation_folder: str, tolerance: float, selected: frozenset):
    """Array-task worker: statistics and per-simulation plots for one sim."""
    sim_plots = selected & SIMULATION_PLOTS
    if not sim_plots:
        print(f"Nothing to do for {simulation_folder}: no per-simulation plots selected")
        return
    if not os.path.isdir(simulation_folder):
        sys.exit(f"Simulation folder not found: {simulation_folder}")

    try:
        process_simulation(simulation_folder, tolerance, sim_plots)
    except Exception as e:
        print(f"❌ Failed: {simulation_folder} ({e})")
        raise

    print(f"✅ Completed: {simulation_folder}")


def run_stats_stage(batch_dir_raw: str, tolerance: float):
    """Stats array-task worker: compute one batch's statistics and store
    them as stats_<batch>.json in the current working directory (the RUN
    directory via --chdir), for the batch-level plot jobs to load."""
    batch_dir = Path(batch_dir_raw).resolve()

    simulation_folders = [
        os.path.join(batch_dir, entry)
        for entry in os.listdir(batch_dir)
        if os.path.isdir(os.path.join(batch_dir, entry))
    ]
    if not simulation_folders:
        print(f"Warning: no simulation folders found in {batch_dir}")

    stats = []
    failed_runs = 0
    for simulation_folder in tqdm(
        simulation_folders,
        dynamic_ncols=True,
        desc=os.path.basename(batch_dir),
    ):
        try:
            sim_stats = process_simulation(simulation_folder, tolerance, frozenset())
            # Per-simulation run timings (None when the sources are missing):
            # flow from OPM's end-of-run summary, IP from the IP worker's
            # timing.json. Carried in the stats JSON; no plot uses them.
            sim_stats.flow_time_s = read_flow_time(simulation_folder)
            sim_stats.ip_time_s = read_ip_time(simulation_folder)
            stats.append(sim_stats)
        except Exception as e:
            failed_runs += 1
            tqdm.write(f"❌ Failed: {simulation_folder} ({e})")
            traceback.print_exception(type(e), e, e.__traceback__)

    out_path = Path.cwd() / f"stats_{batch_dir.name}.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "tolerance": tolerance,
                "batch": batch_dir.name,
                "simulations": [sim_to_json(s) for s in stats],
            },
            f,
            indent=2,
        )

    if not failed_runs:
        print(f"Done. No failed runs out of {len(simulation_folders)} simulations")
    else:
        print(f"Done. Failed {failed_runs}/{len(simulation_folders)} simulations")
    print(f"Saved stats: {out_path}")


def run_batch_stage(run_dir_raw: str, tolerance: float, selected: frozenset):
    """Batch-plot job worker: one or more batch-level plots for a run.

    Loads the per-simulation statistics from the stats_BATCH-<name>.json
    files written by the stats stage when they are available (and were
    computed with the same tolerance); otherwise recomputes them by calling
    process_simulation without per-simulation plots. Batch-level outputs
    are written to the current working directory (the RUN directory via
    --chdir).
    """
    run_dir = Path(run_dir_raw).resolve()

    config_path = run_dir / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Could not find {config_path}")

    config = load_config(config_path)
    experiments = parse_experiments(config, run_dir)

    batch_plots = [name for name in BATCH_PLOT_ORDER if name in selected]

    stats_by_batch, missing = load_stats_json(
        run_dir, [batch_dir.name for _, _, batch_dir in experiments], tolerance
    )

    if stats_by_batch is not None:
        for name in missing:
            print(f"Skipping {name}: no stats file (its stats task did not run or failed)")
        total = sum(len(sims) for sims in stats_by_batch.values())
        print(f"Loaded statistics for {total} simulations from stats_*.json files")
    else:
        batches = discover_batches([str(batch_dir) for _, _, batch_dir in experiments])
        if not batches:
            sys.exit("No batch folders found")

        stats_by_batch = {}
        failed_runs = 0
        total_runs = 0

        for batch_folder, simulation_folders in batches.items():
            stats = []
            for simulation_folder in tqdm(
                simulation_folders,
                dynamic_ncols=True,
                desc=os.path.basename(batch_folder),
            ):
                total_runs += 1
                try:
                    stats.append(
                        process_simulation(simulation_folder, tolerance, frozenset())
                    )
                except Exception as e:
                    failed_runs += 1
                    tqdm.write(f"❌ Failed: {simulation_folder} ({e})")
                    traceback.print_exception(type(e), e, e.__traceback__)
            stats_by_batch[batch_folder] = stats

        if not failed_runs:
            print(f"Done. No failed runs out of {total_runs} simulations")
        else:
            print(f"Done. Failed {failed_runs}/{total_runs} simulations")

    if not batch_plots:
        return

    print("Generating batch-level plots...")
    for name in batch_plots:
        try:
            BATCH_PLOTS[name](stats_by_batch)
        except Exception as e:
            print(f"❌ Plot '{name}' failed: {e}")
            traceback.print_exc()


def submit_run(run_dir_raw: str, selected: frozenset, tolerance: float,
               dependencies=None):
    """Submission mode: read <run_dir>/config.yaml, submit the plot jobs.

    One array job per batch for the per-simulation plots (if any are
    selected), one stats array job writing stats_BATCH-<name>.json per
    batch, and one job per selected batch-level plot chained to the
    stats job with --dependency=afterany (if any are selected). All jobs
    are submitted at the same time; the batch-level plot jobs start
    automatically once the stats job has terminated.

    dependencies optionally maps experiment name -> job id of the upstream
    stage (the IP array job of that batch): each per-simulation plot
    array is chained to its batch's upstream job, and the stats array
    job to all of them (afterany). Without dependencies the jobs are
    submitted without --dependency (manual mode, after the upstream
    stages have finished).

    Returns {job name: job id}.
    """
    repo_root = Path(__file__).resolve().parent
    run_dir = Path(run_dir_raw).resolve()

    config_path = run_dir / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Could not find {config_path}")

    try:
        config = load_config(config_path)
    except Exception as e:
        raise RuntimeError(f"Failed to read configuration {config_path}") from e

    experiments = parse_experiments(config, run_dir)

    sim_plots = selected & SIMULATION_PLOTS
    batch_plots = [name for name in BATCH_PLOT_ORDER if name in selected]

    upstream = {
        name: dependencies[name]
        for name, _, _ in experiments
        if dependencies is not None and name in dependencies
    }
    if upstream:
        stats_dependency = (
            "afterany:" + ":".join(str(job_id) for job_id in upstream.values())
        )
    else:
        stats_dependency = None

    print(f"Run directory: {run_dir}")
    venv_activate = repo_root / "venv/bin/activate"

    job_ids = {}

    if batch_plots:
        # Stats array job: task <i> computes the statistics of the i-th
        # batch and stores them as stats_BATCH-<name>.json in the RUN
        # directory (one core per task, like the other arrays).
        stats_job_id = submit_job(
            "plots-stats",
            run_dir,
            "stats-%a.log",
            source_and_call(
                venv_activate,
                Path(__file__).resolve(),
                [
                    "--stats-stage", "${batches[$SLURM_ARRAY_TASK_ID]}",
                    "--tolerance", repr(tolerance),
                ],
                pre=["batches=(" + " ".join(
                    batch_dir.name for _, _, batch_dir in experiments
                ) + ")"],
            ),
            array_last=len(experiments) - 1,
            time_limit=TIME_LIMIT,
            dependency=stats_dependency,
        )
        if stats_job_id is None:
            raise RuntimeError("Could not parse the stats job id from sbatch output")
        job_ids["plots-stats"] = stats_job_id

        # One job per selected batch-level plot, started automatically once
        # the stats job has terminated (afterany: a failed stats task
        # skips its batch in the plots instead of blocking them forever).
        for name in batch_plots:
            job_ids[f"plots-{name}"] = submit_job(
                f"plots-{name}",
                run_dir,
                f"plots-{name}.log",
                source_and_call(
                    venv_activate,
                    Path(__file__).resolve(),
                    [
                        "--batch-stage", str(run_dir),
                        "--plots", name,
                        "--tolerance", repr(tolerance),
                    ],
                ),
                dependency=f"afterany:{stats_job_id}",
                time_limit=TIME_LIMIT,
            )

    if sim_plots:
        plots_arg = ",".join(sorted(sim_plots))
        for name, nsimulations, batch_dir in experiments:
            job_ids[f"{name}-plots"] = submit_job(
                f"{name}-plots",
                batch_dir,
                "SIMULATION-%a/plots.log",
                source_and_call(
                    venv_activate,
                    Path(__file__).resolve(),
                    [
                        "--simulation", "SIMULATION-${SLURM_ARRAY_TASK_ID}",
                        "--plots", plots_arg,
                        "--tolerance", repr(tolerance),
                    ],
                ),
                array_last=nsimulations - 1,
                time_limit=TIME_LIMIT,
                dependency=(
                    f"afterany:{upstream[name]}" if name in upstream else None
                ),
            )

    return job_ids


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "run_dir",
        nargs="?",
        metavar="RUN_DIR",
        help="submission mode: run directory containing config.yaml",
    )
    parser.add_argument(
        "--simulation",
        metavar="SIM_DIR",
        help="worker mode: per-simulation plots for one simulation folder",
    )
    parser.add_argument(
        "--stats-stage",
        metavar="BATCH_DIR",
        dest="stats_stage",
        help="worker mode: compute one batch's statistics into stats_<batch>.json",
    )
    parser.add_argument(
        "--batch-stage",
        metavar="RUN_DIR",
        dest="batch_stage",
        help="worker mode: batch-level plots for all batches of RUN_DIR",
    )
    parser.add_argument(
        "--plots",
        default="all",
        metavar="LIST",
        help=(
            "comma-separated plots to generate (default: all). "
            f"Choices: {', '.join(sorted(ALL_PLOT_NAMES))}, all"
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

    worker_modes = [args.simulation, args.stats_stage, args.batch_stage]
    if sum(mode is not None for mode in worker_modes) > 1:
        parser.error(
            "--simulation, --stats-stage and --batch-stage are mutually exclusive"
        )
    if any(mode is not None for mode in worker_modes) and args.run_dir is not None:
        parser.error(
            "RUN_DIR cannot be combined with --simulation, --stats-stage or --batch-stage"
        )

    if args.simulation is not None:
        run_simulation_worker(args.simulation, args.tolerance, selected)
    elif args.stats_stage is not None:
        run_stats_stage(args.stats_stage, args.tolerance)
    elif args.batch_stage is not None:
        run_batch_stage(args.batch_stage, args.tolerance, selected)
    elif args.run_dir is None:
        parser.error(
            "provide RUN_DIR (submission mode), "
            "or --simulation/--stats-stage/--batch-stage (worker modes)"
        )
    else:
        submit_run(args.run_dir, selected, args.tolerance)


if __name__ == "__main__":
    main()
