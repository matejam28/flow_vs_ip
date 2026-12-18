"""Per-simulation data loading and statistics.

SimulationData holds one simulation's loaded state (grid/poro/perm, the
breakthrough restart state, the invasion percolation log); collect_statistics
turns it into the picklable SimulationStats summary the batch-level plots
consume. sim_to_json / load_stats_json serialize the summaries for the
stats array job of the plots stage.
"""

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
from resdata.grid import Grid, ResdataRegion
from resdata.resfile import ResdataInitFile, ResdataRestartFile
from tqdm import tqdm

from common import DECK_BASENAME, NUM_LAYERS, SIGMA, THETA, TOP_LAYER_INDEX
from plot_scripts.constants import (
    BAR_TO_PA,
    DIAG_LAMBDA,
    DIAG_PT,
    IP_FILE_CANDIDATES,
    MD_TO_M2,
)


# -------------------------------------------------
# PER-SIMULATION DATA / STATISTICS CONTAINERS
# -------------------------------------------------
@dataclass
class SimulationStats:
    """Summary statistics of one simulation, computed by the worker pool.

    Flow fields are None when the simulation has no restart file or no flow
    breakthrough was found; IP fields are None when there is no invasion
    percolation log.
    """

    folder: str
    breakthrough_step: Optional[int] = None
    total_sgas_flow: Optional[float] = None
    total_sgas_ip: Optional[float] = None
    layer_sgas_flow: List[float] = field(default_factory=list)
    layer_sgas_ip: List[float] = field(default_factory=list)
    layer_invaded_flow: List[int] = field(default_factory=list)
    layer_invaded_ip: List[int] = field(default_factory=list)
    porosity_average: Optional[float] = None
    sgas_flow_average: Optional[float] = None
    sgas_ip_average: Optional[float] = None
    flow_time_s: Optional[float] = None
    ip_time_s: Optional[float] = None


@dataclass
class SimulationData:
    """Loaded per-simulation state shared by the plotting functions.

    Never leaves the worker process (contains resdata objects that are not
    cheaply picklable); only SimulationStats is returned to the main process.
    """

    folder: str
    grid: Any
    poro: Any                       # resdata PORO keyword
    perm: Any                       # average of PERMX/PERMY, m2 (resdata keyword)
    perm_x: Any                     # PERMX only, m2 (resdata keyword, diagnostics)
    breakthrough_step: Optional[int]
    breakthrough_cell_flow: Any     # resdata cell
    sgas_flow: Any                  # resdata SGAS keyword at breakthrough
    invasion_records: Optional[List[Tuple[int, int, int, Optional[float]]]]
    facies: Optional[np.ndarray]


# -------------------------------------------------
# LOADING HELPERS
# -------------------------------------------------
def find_ip_file(simulation_folder: str) -> Optional[str]:
    """Return the first existing invasion percolation log, or None."""
    for candidate in IP_FILE_CANDIDATES:
        path = os.path.join(simulation_folder, candidate)
        if os.path.isfile(path):
            return path
    return None


def read_invasion_records(ip_path: str) -> List[Tuple[int, int, int, Optional[float]]]:
    """Parse an invasion percolation log into (i, j, k, pc_pa) records.

    The pc column is in bar in the log and converted to Pa here. The value is
    None for logs without a pressure column (older formats).
    """
    records = []
    with open(ip_path) as ip_file:
        for line in ip_file:
            fields = [f.strip() for f in line.split(",")]
            if len(fields) < 3:
                raise ValueError(f"Malformed line in {ip_path}: {line!r}")
            i, j, k = int(fields[0]), int(fields[1]), int(fields[2])
            pc = float(fields[3]) * BAR_TO_PA if len(fields) > 3 and fields[3] else None
            records.append((i, j, k, pc))
    return records


def invasion_max_pc(records: List[Tuple[int, int, int, Optional[float]]]) -> float:
    """Maximum capillary pressure (Pa) over the invasion path."""
    pcs = [pc for (_, _, _, pc) in records]
    if any(pc is None for pc in pcs):
        raise RuntimeError(
            "Invasion percolation log is missing capillary pressure values"
        )
    return max(pcs)


def find_breakthrough_step(restart_file, grid, tolerance: float):
    """Reverse linear scan for the first report step where the top layer is invaded.

    Walks the report steps backwards from the last one until the threshold
    is no longer reached, and returns the last invaded step found: the first
    step of the final contiguous invasion, i.e. the breakthrough the run
    ended on. Unlike the binary search used before, this cannot be thrown
    off by transient threshold crossings earlier in the schedule (relevant
    when temporarily using a different tolerance): an early crossing counts
    as the breakthrough only if the invasion holds continuously from there
    up to the last report step.

    Returns (step, breakthrough_cell) or (None, None) when no report step
    has top-layer cells with SGAS above `tolerance`.
    """
    step = restart_file.num_report_steps() - 1
    breakthrough_step = None
    invaded = None

    while step >= 0:
        sgas = restart_file.iget_named_kw("SGAS", step)

        region = ResdataRegion(grid, False)
        region.select_kslice(TOP_LAYER_INDEX, TOP_LAYER_INDEX)
        region.select_more(sgas, tolerance, intersect=True)

        active = region.get_active_list()
        if not active:
            break

        breakthrough_step = step
        invaded = active
        step -= 1

    if breakthrough_step is None:
        return None, None

    return breakthrough_step, grid.cell(active_index=invaded[0])


def load_simulation_data(simulation_folder: str, tolerance: float) -> SimulationData:
    """Load grid/init/restart files and the invasion percolation log.

    A missing restart file or IP log does not raise; the corresponding
    statistics are simply skipped (with a warning), as earlier versions
    of the pipeline did.
    """
    grid_path = os.path.join(simulation_folder, f"{DECK_BASENAME}.EGRID")
    init_path = os.path.join(simulation_folder, f"{DECK_BASENAME}.INIT")
    restart_path = os.path.join(simulation_folder, f"{DECK_BASENAME}.UNRST")

    grid = Grid(grid_path)
    init_file = ResdataInitFile(grid, init_path)

    poro = init_file.iget_named_kw("PORO", 0)
    permx = init_file.iget_named_kw("PERMX", 0)  # millidarcy
    permy = init_file.iget_named_kw("PERMY", 0)  # millidarcy
    perm = (permx + permy) * 0.5 * MD_TO_M2  # m2
    perm_x = permx * MD_TO_M2  # m2, PERMX only (used by the diagnostics)

    restart_file = None
    breakthrough_step = None
    breakthrough_cell_flow = None
    sgas_flow = None

    if os.path.isfile(restart_path):
        restart_file = ResdataRestartFile(grid, restart_path)
        breakthrough_step, breakthrough_cell_flow = find_breakthrough_step(
            restart_file, grid, tolerance
        )
        if breakthrough_step is not None:
            sgas_flow = restart_file.iget_named_kw("SGAS", breakthrough_step)
        else:
            tqdm.write(
                f"⚠️  No flow breakthrough found in {simulation_folder}; "
                f"flow statistics skipped"
            )
    else:
        tqdm.write(
            f"⚠️  Could not find {restart_path}; flow statistics skipped"
        )

    ip_path = find_ip_file(simulation_folder)
    invasion_records = None
    if ip_path is not None:
        invasion_records = read_invasion_records(ip_path)
    else:
        tqdm.write(
            f"⚠️  Could not find an invasion percolation log in {simulation_folder}; "
            f"IP statistics skipped"
        )

    facies = None
    geondata_path = os.path.join(simulation_folder, "geon_data.npz")
    if os.path.isfile(geondata_path):
        facies = np.load(geondata_path).get("facies")

    return SimulationData(
        folder=simulation_folder,
        grid=grid,
        poro=poro,
        perm=perm,
        perm_x=perm_x,
        breakthrough_step=breakthrough_step,
        breakthrough_cell_flow=breakthrough_cell_flow,
        sgas_flow=sgas_flow,
        invasion_records=invasion_records,
        facies=facies,
    )


# -------------------------------------------------
# STATISTICS COLLECTION
# -------------------------------------------------
def invaded_active_indices(grid, records) -> set:
    """Active indices invaded up to and including breakthrough.

    Breakthrough is the first record in the top layer; the IP runner stops
    writing there, so this covers the whole log for complete runs.
    """
    invaded = set()
    for i, j, k, _ in records:
        cell = grid.cell(i=i, j=j, k=k)
        invaded.add(cell.active_index)
        if k == TOP_LAYER_INDEX:
            break
    return invaded


def flow_layer_statistics(grid, poro, sgas, tolerance: float):
    """PV-weighted SGAS (total and per layer) and invaded counts (Flow).

    The total is accumulated in one pass over the whole top region in active
    index order, keeping the results bit-for-bit comparable with earlier
    runs of the pipeline.
    """
    layer_sgas = []
    layer_invaded = []

    for layer in range(NUM_LAYERS):
        region = ResdataRegion(grid, False)
        region.select_kslice(layer, layer)
        cells = region.get_active_list()

        sgas_sum = 0.0
        pv_sum = 0.0
        invaded_count = 0
        for ai in cells:
            pv = poro[ai] * grid.cell_volume(active_index=ai)
            sgas_sum += sgas[ai] * pv
            pv_sum += pv
            if sgas[ai] > tolerance:
                invaded_count += 1

        layer_sgas.append(sgas_sum / pv_sum if pv_sum > 0 else 0.0)
        layer_invaded.append(invaded_count)

    region_top = ResdataRegion(grid, False)
    region_top.select_kslice(TOP_LAYER_INDEX, TOP_LAYER_INDEX + NUM_LAYERS - 1)

    total_sgas = 0.0
    total_pv = 0.0
    for ai in region_top.get_active_list():
        pv = poro[ai] * grid.cell_volume(active_index=ai)
        total_sgas += sgas[ai] * pv
        total_pv += pv

    total = total_sgas / total_pv if total_pv > 0 else 0.0
    return total, layer_sgas, layer_invaded


def ip_layer_statistics(grid, poro, invaded: set):
    """PV-weighted SGAS (total and per layer) and invaded counts (IP)."""
    layer_sgas = []
    layer_invaded = []

    for layer in range(NUM_LAYERS):
        region = ResdataRegion(grid, False)
        region.select_kslice(layer, layer)
        cells = region.get_active_list()

        sgas_sum = 0.0
        pv_sum = 0.0
        for ai in cells:
            pv = poro[ai] * grid.cell_volume(active_index=ai)
            if ai in invaded:
                sgas_sum += pv
            pv_sum += pv

        layer_sgas.append(sgas_sum / pv_sum if pv_sum > 0 else 0.0)
        layer_invaded.append(sum(1 for ai in cells if ai in invaded))

    region_top = ResdataRegion(grid, False)
    region_top.select_kslice(TOP_LAYER_INDEX, TOP_LAYER_INDEX + NUM_LAYERS - 1)

    total_sgas = 0.0
    total_pv = 0.0
    for ai in region_top.get_active_list():
        pv = poro[ai] * grid.cell_volume(active_index=ai)
        if ai in invaded:
            total_sgas += pv
        total_pv += pv

    total = total_sgas / total_pv if total_pv > 0 else 0.0
    return total, layer_sgas, layer_invaded


def get_jval(pc, poro, perm, sigma=SIGMA, theta=THETA) -> float:
    """Leverett J-value: pc * sqrt(k / phi) / (sigma * cos(theta))."""
    return pc * math.sqrt(perm / poro) / (sigma * math.cos(theta))


def sgas_ip_diagnostics_average(data: SimulationData) -> Optional[float]:
    """SGAS_IP average as printed by the per-simulation diagnostics.

    Uses PERMX only and its own Brooks-Corey inversion parameters. The average
    divides the sum over the full (nx, ny, nz) array by the number of active
    cells in the top NUM_LAYERS layers.
    """
    grid = data.grid
    nx, ny, nz, _ = grid.get_dims()

    try:
        max_pc = invasion_max_pc(data.invasion_records)
    except RuntimeError:
        return None

    sgas_ip_cells = np.zeros(shape=(nx, ny, nz))
    for i, j, k, _ in data.invasion_records:
        ai = grid.get_active_index(ijk=(i, j, k))
        jval = get_jval(max_pc, data.poro[ai], data.perm_x[ai])
        sgas_ip_cells[i, j, k] = (jval / DIAG_PT) ** (-1 / DIAG_LAMBDA)

    top_region = ResdataRegion(grid, False)
    top_region.select_kslice(TOP_LAYER_INDEX, TOP_LAYER_INDEX + NUM_LAYERS - 1)
    return np.sum(sgas_ip_cells) / top_region.active_size()


def collect_statistics(data: SimulationData, tolerance: float) -> SimulationStats:
    """Compute all per-simulation summary statistics."""
    stats = SimulationStats(folder=data.folder)
    grid = data.grid
    poro = data.poro

    stats.breakthrough_step = data.breakthrough_step

    if data.sgas_flow is not None:
        (
            stats.total_sgas_flow,
            stats.layer_sgas_flow,
            stats.layer_invaded_flow,
        ) = flow_layer_statistics(grid, poro, data.sgas_flow, tolerance)

    if data.invasion_records is not None:
        invaded = invaded_active_indices(grid, data.invasion_records)
        (
            stats.total_sgas_ip,
            stats.layer_sgas_ip,
            stats.layer_invaded_ip,
        ) = ip_layer_statistics(grid, poro, invaded)

        top_region = ResdataRegion(grid, False)
        top_region.select_kslice(TOP_LAYER_INDEX, TOP_LAYER_INDEX + NUM_LAYERS - 1)
        stats.porosity_average = poro.sum(mask=top_region) / top_region.active_size()
        if data.sgas_flow is not None:
            stats.sgas_flow_average = (
                data.sgas_flow.sum(mask=top_region) / top_region.active_size()
            )
        stats.sgas_ip_average = sgas_ip_diagnostics_average(data)

    return stats




# -------------------------------------------------
# RUN TIMING (flow from out.log, IP from timing.json)
# -------------------------------------------------
def read_flow_time(simulation_folder: str) -> Optional[float]:
    """Flow process time (setup + simulation, seconds) from OPM's end-of-run
    summary in out.log. None when the summary block is missing (e.g. a run
    that crashed before printing it) or cannot be parsed.
    """
    path = os.path.join(simulation_folder, "out.log")
    setup = None
    simulation = None
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("Setup time:"):
                    setup = float(line.split(":", 1)[1].split()[0])
                elif line.startswith("Simulation time:"):
                    simulation = float(line.split(":", 1)[1].split()[0])
    except (OSError, ValueError, IndexError):
        return None
    if setup is None or simulation is None:
        return None
    return setup + simulation


def read_ip_time(simulation_folder: str) -> Optional[float]:
    """Invasion percolation wall time (seconds) from the timing.json the IP
    worker writes into the simulation folder. None when the file is absent
    (runs from before the IP worker recorded its timing) or unusable.
    """
    path = os.path.join(simulation_folder, "timing.json")
    try:
        with open(path) as f:
            value = json.load(f).get("ip_wall_s")
        return float(value) if value is not None else None
    except (OSError, ValueError, TypeError):
        return None


# -------------------------------------------------
# STATS JSON (written by the stats stage, read by the batch stage)
# -------------------------------------------------
def sim_to_json(sim: SimulationStats) -> dict:
    """SimulationStats as a JSON-friendly dict (loads via SimulationStats(**d))."""
    return {
        "folder": sim.folder,
        "breakthrough_step": sim.breakthrough_step,
        "total_sgas_flow": sim.total_sgas_flow,
        "total_sgas_ip": sim.total_sgas_ip,
        "layer_sgas_flow": [float(v) for v in sim.layer_sgas_flow],
        "layer_sgas_ip": [float(v) for v in sim.layer_sgas_ip],
        "layer_invaded_flow": [int(v) for v in sim.layer_invaded_flow],
        "layer_invaded_ip": [int(v) for v in sim.layer_invaded_ip],
        "porosity_average": sim.porosity_average,
        "sgas_flow_average": sim.sgas_flow_average,
        "sgas_ip_average": sim.sgas_ip_average,
        "flow_time_s": sim.flow_time_s,
        "ip_time_s": sim.ip_time_s,
    }


def load_stats_json(run_dir: Path, batch_names, tolerance: float):
    """Load the per-batch statistics JSON files written by the stats stage.

    Returns (stats_by_batch, missing): stats_by_batch maps the absolute
    batch folder to its list of SimulationStats, and missing lists the
    batches without a stats file (their plots are skipped). Returns
    (None, batch_names) when the files cannot be used at all — none exist,
    or any existing file was written for a different tolerance — in which
    case the caller recomputes the statistics itself.
    """
    stats_by_batch = {}
    missing = []
    for name in batch_names:
        path = run_dir / f"stats_{name}.json"
        if not path.is_file():
            missing.append(name)
            continue
        with open(path) as f:
            data = json.load(f)
        if data.get("tolerance") != tolerance:
            print(
                f"{path.name} was written for tolerance {data.get('tolerance')}, "
                f"not {tolerance} — recomputing the statistics"
            )
            return None, list(batch_names)
        stats_by_batch[str(run_dir / name)] = [
            SimulationStats(**sim) for sim in data["simulations"]
        ]
    if not stats_by_batch:
        return None, list(batch_names)
    return stats_by_batch, missing


