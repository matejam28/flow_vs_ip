"""Terminate the simulation once CO2 breakthrough occurs in the top layer.

This script is called by OPM Flow through the PYACTION keyword in
EQUIL_breakthrough.DATA (with 'UNLIMITED' run count, i.e. at the end of every
successful timestep).

The embedded Python environment (module opm_embedded) does not expose
cell-level saturations directly, so the check reads the SGAS keyword of the
latest report step from the unified restart file (EQUIL_BREAKTHROUGH.UNRST)
that OPM Flow writes at report step boundaries. This is exactly the same
data that the post-processing scripts (submit_plots.py) use to
define breakthrough.

Breakthrough condition (same as the post-processing):

    any cell in the top layer (k=1) with SGAS > TOLERANCE

When the condition is met, the EXIT keyword is inserted into the schedule,
which terminates the simulation cleanly at the start of the next report step
("Stopping simulation since EXIT was triggered by an action keyword."). The
restart file written for the current report step is kept, so the
post-processing (which locates the breakthrough by scanning the restart
steps backwards from the last one) is unaffected by the early exit.

The script never raises: any problem with the check itself is logged and the
simulation continues normally.
"""

import os

import opm_embedded
from opm.io.ecl import EGrid, ERst

# SGAS threshold treated as invaded. Must match the post-processing scripts
# (DEFAULT_TOLERANCE in submit_plots.py).
TOLERANCE = 1.0e-2

# 1-based index of the top reservoir layer in which breakthrough is detected
# (deck convention; EGrid uses 0-based indices internally).
TOP_LAYER_K = 1

# Flow writes output files with the (uppercased) basename of the deck.
CASE_BASENAME = "EQUIL_BREAKTHROUGH"

schedule = opm_embedded.current_schedule
report_step = opm_embedded.current_report_step

# The module globals persist across PYACTION calls (the module is reloaded,
# not re-imported), so `_breakthrough_state` is created once and reused.
_state = globals().setdefault("_breakthrough_state", {
    "checked_report_steps": set(),
    "top_active_indices": None,
    "exiting": False,
    "broken": False,
})


def _find_output_file(filename):
    """Locate an output file next to this script (the deck / output
    directory in the batch setup) or, as a fallback, in the working
    directory of the flow process."""
    search_dirs = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
    for directory in search_dirs:
        path = os.path.join(directory, filename)
        if os.path.isfile(path):
            return path
    return None


def _top_layer_active_indices():
    """Active indices of all cells in the top layer (computed once)."""
    if _state["top_active_indices"] is None:
        egrid_path = _find_output_file(f"{CASE_BASENAME}.EGRID")
        if egrid_path is None:
            return None
        grid = EGrid(egrid_path)
        nx, ny, _nz = grid.dimension
        # EGrid.active_index expects 0-based indices. It returns -1 for
        # inactive cells (e.g. cells removed by MINPV), which MUST be
        # excluded: a -1 index would silently read the LAST element of
        # the SGAS array (a bottom-layer cell) instead of a top-layer
        # cell and could report a false breakthrough. Skipping inactive
        # cells matches the post-processing (ResdataRegion operates on
        # active cells only).
        _state["top_active_indices"] = [
            idx
            for idx in (
                grid.active_index(i, j, TOP_LAYER_K - 1)
                for i in range(nx)
                for j in range(ny)
            )
            if idx != -1
        ]
    return _state["top_active_indices"]


def _breakthrough_reached():
    """Check the latest restart report step for top-layer breakthrough."""
    unrst_path = _find_output_file(f"{CASE_BASENAME}.UNRST")
    if unrst_path is None:
        # No restart file yet (start of the run); try again next report step.
        return None

    top_indices = _top_layer_active_indices()
    if top_indices is None:
        return None

    restart = ERst(unrst_path)
    steps = [s for s in restart.report_steps if ("SGAS", s) in restart]
    if not steps:
        return None

    latest_step = max(steps)
    sgas = restart["SGAS", latest_step]
    max_top_sgas = float(max(sgas[top_indices]))

    if max_top_sgas > TOLERANCE:
        return latest_step, max_top_sgas
    return None


# ---------------------------------------------------------------------
# Run once per report step: PYACTION is called at the end of every
# timestep, but the restart file only changes at report step boundaries.
# ---------------------------------------------------------------------
if not _state["exiting"] and not _state["broken"] \
        and report_step not in _state["checked_report_steps"]:

    _state["checked_report_steps"].add(report_step)

    try:
        result = _breakthrough_reached()
    except Exception as e:  # noqa: BLE001 - never abort the simulation
        # E.g. the restart file exists but is still being written, or the
        # EGRID file could not be opened. Log it once and stop checking.
        _state["broken"] = True
        opm_embedded.OpmLog.warning(
            f"breakthrough_exit: disabling the breakthrough check ({e})"
        )
        result = None

    if result is not None:
        step, max_sgas = result
        _state["exiting"] = True
        opm_embedded.OpmLog.info(
            f"breakthrough_exit: breakthrough in the top layer - "
            f"max SGAS {max_sgas:.4g} > {TOLERANCE:g} in restart report "
            f"step {step}. Terminating the simulation."
        )
        # EXIT (with the default exit code 0) terminates the simulation at
        # the start of the next report step, after the output for the
        # current report step has been written.
        schedule.insert_keywords("EXIT\n/")
