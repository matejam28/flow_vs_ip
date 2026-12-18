"""Invasion percolation on the breakthrough state, submitted through SLURM.

Submission mode (from anywhere; reads the run's own config.yaml copy):
    python submit_invasion_percolation.py RUN_DIR

    Reads RUN_DIR/config.yaml (the copy written by submit_runs.py) and
    submits one SLURM array job per experiment BATCH-<name>. Array task
    <i> runs the invasion percolation for SIMULATION-<i>, single-threaded
    on one core, and writes invasion_percolation_rewrite.out (plus
    timing.json, the wall time of the percolation run) into the
    simulation folder. Logs: BATCH-<name>/SIMULATION-<i>/invasion.log.
    Run this stage after the flow simulations have finished. submit_all.py
    instead calls submit_run() directly and chains each batch's IP job to
    its flow array job with --dependency=afterany.

Worker mode (what the array tasks run; also usable manually, e.g. to redo
a single realization):
    python submit_invasion_percolation.py --simulation SIMULATION-3
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from resdata.grid import Grid
from resdata.resfile import ResdataInitFile

from common import (
    DECK_BASENAME,
    NUM_LAYERS,
    SIGMA,
    THETA,
    TOP_LAYER_INDEX,
    load_config,
    parse_experiments,
    source_and_call,
    submit_job,
)


# -------------------------------------------------
# IP-STAGE CONSTANTS (deliberately preserved discrepancies)
# -------------------------------------------------
# These values intentionally differ from the plotting stage's counterparts
# (MD_TO_M2 = 9.869233e-16 and the J->SGAS inversion parameters in
# plot_scripts/constants.py) and are kept as-is: changing either would
# change the invasion percolation outputs. See plot_scripts/constants.py
# for the plotting-side values.
IP_MD_TO_M2 = 9.869E-16
IP_J_VAL = 0.102124654764987


def invasion_percolation(simulation_folder):
    """Invasion percolation over the flow grid, output-identical to the
    resdata-region implementation this replaces (verified byte-for-byte
    over all 50 production simulations and the discussion cases).

    The percolation state is kept in active-indexed numpy arrays instead
    of ResdataRegion objects: the frontier is a pc-valued array (inf =
    not on the border) and the per-iteration minimum is a single argmin
    whose first-minimum tie-break equals the original's scan over the
    ascending active-index list. This removes the per-iteration
    O(border) python min-scan and region churn that made the cost grow
    with the plume; the loop is now a constant ~0.03 ms per iteration
    (~200x faster on the discussion case, more on large plumes).
    """
    grid = Grid(os.path.join(simulation_folder, f"{DECK_BASENAME}.EGRID"))
    init_file = ResdataInitFile(grid, os.path.join(simulation_folder, f"{DECK_BASENAME}.INIT"))

    nx = grid.nx
    ny = grid.ny
    nz = grid.nz
    nactive = grid.get_num_active()

    top_layer_index = TOP_LAYER_INDEX
    bot_layer_index = NUM_LAYERS - 1

    poro = np.asarray(init_file.iget_named_kw("PORO", 0))
    permx = np.asarray(init_file.iget_named_kw("PERMX", 0))
    permy = np.asarray(init_file.iget_named_kw("PERMY", 0))
    perm = (permx + permy) * 0.5

    # Capillary pressure via the J-function, element-wise in the original's
    # operation order; the float32 round-trip replicates the original's
    # ResdataKW(RD_FLOAT) storage, which the percolation (and the printed
    # values) ran on -- without it the fields differ in the last bits and
    # the invasion order eventually diverges.
    pc = np.sqrt(poro / (perm * IP_MD_TO_M2)) * SIGMA * math.cos(THETA) * IP_J_VAL
    pc = pc.astype(np.float32).astype(np.float64)

    # Active cells in ascending global-index order (resdata assigns active
    # indices that way; asserted below because the argmin tie-break and
    # the border seeding rely on it).
    ijk = np.array([grid.get_ijk(active_index=ai) for ai in range(nactive)])
    i_arr, j_arr, k_arr = ijk[:, 0], ijk[:, 1], ijk[:, 2]
    g_arr = i_arr + j_arr * nx + k_arr * nx * ny
    assert np.all(np.diff(g_arr) > 0), "active indices not in ascending global order"
    g2a = np.full(nx * ny * nz, -1, dtype=np.int64)
    g2a[g_arr] = np.arange(nactive)

    # Active index of each face neighbour, -1 outside the grid or in an
    # inactive (MINPV) cell; columns follow the original's traversal
    # order: i-, j-, k-, i+, j+, k+.
    neighbours = np.full((nactive, 6), -1, dtype=np.int64)
    for t, (di, dj, dk) in enumerate(
        ((-1, 0, 0), (0, -1, 0), (0, 0, -1), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    ):
        ni, nj, nk = i_arr + di, j_arr + dj, k_arr + dk
        valid = (
            (ni >= 0) & (ni < nx) & (nj >= 0) & (nj < ny)
            & (nk >= 0) & (nk < nz)
        )
        neighbours[valid, t] = g2a[ni[valid] + nj[valid] * nx + nk[valid] * nx * ny]

    # Seed: layers below the thin-layer stack are already invaded, the
    # bottom thin layer (layer 9) is the initial border.
    border_pc = np.full(nactive, np.inf)
    invaded = np.zeros(nactive, dtype=bool)
    invaded[k_arr > bot_layer_index] = True
    border_seed = (k_arr == bot_layer_index) & ~invaded
    border_pc[border_seed] = pc[border_seed]

    iter = 0
    breakthrough = False
    lines = []
    with open(os.path.join(simulation_folder, "invasion_percolation_rewrite.out"), "w") as out_file:
        while not breakthrough:
            ai = int(np.argmin(border_pc))
            min_pc = float(pc[ai])
            border_pc[ai] = np.inf
            invaded[ai] = True

            for t in range(6):
                na = neighbours[ai, t]
                if na >= 0 and not invaded[na] and not math.isfinite(border_pc[na]):
                    border_pc[na] = pc[na]

            lines.append(
                f"{int(i_arr[ai])}, {int(j_arr[ai])}, {int(k_arr[ai])}, {min_pc*1e-5}"
            )

            if k_arr[ai] == top_layer_index:
                breakthrough = True

            iter += 1
        out_file.write("\n".join(lines) + "\n")
    return iter


# -------------------------------------------------
# SLURM SUBMISSION / WORKER DRIVER
# -------------------------------------------------
# Resource request for the array tasks (edit to taste): one core,
# single-threaded.
TIME_LIMIT = "01:00:00"


def submit_batch_array(
    batch_dir: Path,
    nsimulations,
    job_name: str,
    venv_activate: Path,
    dependency=None,
):
    """Submit one array job; task <i> post-processes SIMULATION-<i>.

    Returns the job id.
    """
    wrap_cmd = source_and_call(
        venv_activate,
        Path(__file__).resolve(),
        [
            "--simulation",
            "SIMULATION-${SLURM_ARRAY_TASK_ID}",
        ],
    )

    return submit_job(
        job_name,
        batch_dir,
        "SIMULATION-%a/invasion.log",
        wrap_cmd,
        time_limit=TIME_LIMIT,
        array_last=nsimulations - 1,
        dependency=dependency,
    )


def run_simulation(simulation_folder: str):
    """Array-task worker: invasion percolation for one simulation folder.

    On success, records the wall time of the percolation run as
    timing.json ({"ip_wall_s": <seconds>}) in the simulation folder, for
    the stats stage to pick up.
    """
    if not os.path.isdir(simulation_folder):
        sys.exit(f"Simulation folder not found: {simulation_folder}")

    try:
        start = time.perf_counter()
        iterations = invasion_percolation(simulation_folder)
        wall_s = time.perf_counter() - start
    except Exception as e:
        print(f"❌ Failed: {simulation_folder} ({e})")
        raise

    with open(os.path.join(simulation_folder, "timing.json"), "w") as f:
        json.dump({"ip_wall_s": round(wall_s, 3)}, f)

    print(f"✅ Completed: {simulation_folder} ({iterations} iterations, {wall_s:.1f} s)")


def submit_run(run_dir: Path, dependencies=None):
    """Submission mode: read <run_dir>/config.yaml, submit one array job per batch.

    dependencies optionally maps experiment name -> job id (the flow array
    job of that batch, as returned by submit_runs.py); each batch's IP
    array job is then chained to it with --dependency=afterany:<id>, so
    the IP starts as soon as its batch's flow runs have finished. Batches
    without an entry are submitted without a dependency.

    Returns {experiment name: job id}.
    """
    repo_root = Path(__file__).resolve().parent

    config_path = run_dir / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Could not find {config_path}")

    try:
        config = load_config(config_path)
    except Exception as e:
        raise RuntimeError(f"Failed to read configuration {config_path}") from e

    experiments = parse_experiments(config, run_dir)

    print(f"Run directory: {run_dir}")
    venv_activate = repo_root / "venv/bin/activate"

    job_ids = {}
    for name, nsimulations, batch_dir in experiments:
        if dependencies is not None and name in dependencies:
            dependency = f"afterany:{dependencies[name]}"
        else:
            dependency = None
        job_ids[name] = submit_batch_array(
            batch_dir,
            nsimulations,
            f"{name}-ip",
            venv_activate,
            dependency=dependency,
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
        help="worker mode: invasion percolation for one simulation folder",
    )
    args = parser.parse_args()

    if args.simulation is not None:
        if args.run_dir is not None:
            parser.error("RUN_DIR and --simulation are mutually exclusive")
        run_simulation(args.simulation)
    elif args.run_dir is None:
        parser.error(
            "provide RUN_DIR (submission mode) or --simulation SIM_DIR (worker mode)"
        )
    else:
        submit_run(Path(args.run_dir).resolve())


if __name__ == "__main__":
    main()
