"""Submit the discussion runs: flow -> IP -> per-sim plots, plus a stats
job and a cross-case comparison job (per case, or per geology and
realization in --batches mode).

Usage:
    python3 submit_discussion.py [RUN_DIR] [--force]
    python3 submit_discussion.py [RUN_DIR] --batches [--nsimulations N] [--force]
    python3 submit_discussion.py --comparison-stage RUN_DIR
    python3 submit_discussion.py --stats-stage RUN_DIR

    Sets up RUN_DIR (default ./discussion_runs; point it at the cluster
    work area -- each simulation writes ~7 GiB of flow output) with one
    folder per simulation,

        RUN_DIR/BATCH-<case>/SIMULATION-<i>/

    and submits one three-job SLURM chain per simulation. All chains are
    submitted at the same time and run in parallel; each simulation's
    stages are chained with afterok rather than the pipeline's afterany:
    these are single jobs, not arrays, so a failed upstream stage leaves
    nothing for the next one to process and the chain stops instead of
    piling up failures.

      <job>-flow   the model-data step, then OPM Flow in the apptainer
                   image, exactly like the production runs
                   (--enable-tuning=true; every deck carries the explicit
                   TUNING cards and the breakthrough_exit.py PYACTION
                   exit, so each run terminates at CO2 breakthrough in
                   the top layer -- minutes per run, with the TUNING
                   cards bounding the rare no-breakthrough fallback to
                   ~5 h). Log: SIMULATION-<i>/out.log
        -> <job>-ip      invasion percolation worker on the simulation
                         folder (afterok: the flow job).
                         Log: SIMULATION-<i>/invasion.log
        -> <job>-plots   per-simulation figures (slice + 3d), written
                         into the simulation folder (afterok: the ip
                         job). Log: SIMULATION-<i>/plots.log

    Two case sets select the cases, the deck each simulation runs and
    what the model-data step generates; the job structure is identical.

    Discussion set (default; DISCUSSION_CASES below): one simulation per
    case (SIMULATION-0) with the fixed hand-picked realizations from
    discussion_plots/ -- the case's deck is copied as
    EQUIL_breakthrough.DATA, the file name the pipeline expects, together
    with the include files it references. Model step:
    models/make_geon_data.py rebuilds the geon_data.npz from the case's
    PERM/PORO include files -- the facies map drives the gray overlay and
    contour lines in the slice plots. After the chains, one additional
    job renders the pairwise flow comparisons (COMPARISON_PAIRS below;
    plot_scripts/comparison_plots.py): per pair and layer, a three-panel
    figure -- case A | signed difference (A - B) | case B, flow side
    only, with the two flow panels sharing one colour axis -- written as
    comparison_<A>_vs_<B>_layer_<L>.png into RUN_DIR. It needs only the
    flow output, so it is chained to the flow jobs (afterok on all of
    them), not to the IP/plots jobs; cases skipped by the guard already
    have their flow output on disk. In a fully populated run directory
    (every case skipped), the comparison job is submitted on its own,
    which regenerates the figures from the existing output.
    --comparison-stage RUN_DIR is the worker mode that job runs.

    Batch set (--batches): the five production geological
    configurations -- sand_100, layered_70_30, layered_90_10,
    stable_70_30, stable_90_10, the MODELS keys of
    models/gaussian_model_4m.py -- each with --nsimulations N
    (default 1) realizations, and each realization runs ALL FOUR
    physics variants (4m, 3m, linear, no_JF -- the discussion decks)
    on one shared geological realization:

      RUN_DIR/REALIZATION-<geology>-<r>/  one model job per group: it
              draws a fresh geostatistical seed (stored in geon_data.npz)
              and writes PORO_4m.INC/PERM_4m.INC into the group
              directory (models/gaussian_model_4m.py <geology> 1 <dir>),
              then models/make_3m_incs.py derives PORO_3m.INC/PERM_3m.INC
              from them (the thin-layer sections are identical; only the
              CO2-layer count differs). Log: model.log
      RUN_DIR/BATCH-<geology>-<physics>/SIMULATION-<r>/  the group's
              four physics runs: deck + SGWFN table + exit script from
              discussion_plots/ (as in the discussion set); the flow
              job copies the INCs + geon_data.npz from the group
              directory (afterok: the model job), so every variant runs
              the SAME realization and the comparisons isolate the
              physics.

    The comparison job then renders the COMPARISON_PAIRS once per group
    -- comparison_<geology>-r<r>_<A>_vs_<B>_layer_<L>.png -- and the
    stats job aggregates per BATCH-<geology>-<physics> (n = N
    simulations each, ready for timing_stats.py).

    Stats job (both sets): discussion-stats computes the per-case
    statistics JSONs -- stats_BATCH-<case>.json: breakthrough steps,
    plume sizes, per-layer values, and the flow/IP run times read from
    out.log and timing.json; the files the production pipeline's stats
    array job writes and timing_stats.py reads (run timing_stats.py
    RUN_DIR once the job has finished for the summary table and CSV).
    The statistics need the flow and IP output but not the figures, so
    the job is chained to the IP jobs (afterok on all of them) and runs
    in parallel with the plots jobs; like the comparison job it is also
    submitted on its own when every simulation was skipped, regenerating
    the files from the existing output. --stats-stage RUN_DIR is the
    worker mode that job runs.

    The group is the relaunch unit: a group whose four variants all
    have flow output is skipped unless --force; a partially finished
    group reuses the realization already on disk (no new model job,
    same seed) and only submits its missing variants -- all four runs
    of a group always share one realization. --force regenerates the
    model (a NEW seed) and reruns every variant.

    A simulation whose folder already contains EQUIL_BREAKTHROUGH.UNRST
    is skipped with a warning -- use --force to launch over existing
    (e.g. previously aborted) output. The submitted job ids and their
    dependencies are printed and written to RUN_DIR/job-graph.txt.

    Example:
        python3 submit_discussion.py /path/to/work/discussion_runs
        python3 submit_discussion.py /path/to/work/batch_runs --batches
        python3 submit_discussion.py /path/to/work/batch_runs --batches --nsimulations 3
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

from common import (DECK_BASENAME, SRUN_MPI_PLUGIN, source_and_call,
                     submit_job)

# Resource requests (edit to taste). The flow jobs terminate at CO2
# breakthrough through the decks' PYACTION exit (minutes each); these
# limits are generous headroom for the rare no-breakthrough fallback,
# where a run completes the full schedule under the TUNING cards
# (~5 h measured single-core).
FLOW_TIME_LIMIT = "12:00:00"
IP_TIME_LIMIT = "01:00:00"
PLOTS_TIME_LIMIT = "01:00:00"
# The batch groups' model job (geostatistical generation + 3m derivation,
# minutes single-threaded as in the production flow tasks).
MODEL_TIME_LIMIT = "01:00:00"

# The deck file name the pipeline expects (its outputs are the
# EQUIL_BREAKTHROUGH.* files that common.DECK_BASENAME refers to):
# every case's deck is copied under this name.
DECK_FILE = "EQUIL_breakthrough.DATA"

# The PYACTION breakthrough exit the decks reference: copied next to the
# deck (like the include files) since flow resolves it relative to it.
EXIT_SCRIPT = "breakthrough_exit.py"

# (case name, deck in discussion_plots/, include files the deck references)
DISCUSSION_CASES = [
    ("4m", "EQUIL_breakthrough.DATA",
     ["PORO_4m.INC", "PERM_4m.INC", "SGWFN_table.dat"]),
    ("3m", "EQUIL_breakthrough_3m.DATA",
     ["PORO_3m.INC", "PERM_3m.INC", "SGWFN_table.dat"]),
    ("no_JF", "EQUIL_breakthrough_no_JF_multi.DATA",
     ["PORO_4m.INC", "PERM_4m.INC", "SGWFN_table_no_JF.dat"]),
    ("linear", "EQUIL_breakthrough_linear.DATA",
     ["PORO_4m.INC", "PERM_4m.INC", "SGWFN_table_linear.dat"]),
]

# The batch set (--batches): the production geological configurations,
# the MODELS keys of models/gaussian_model_4m.py.
BATCH_CASES = (
    "sand_100",
    "layered_70_30",
    "layered_90_10",
    "stable_70_30",
    "stable_90_10",
)

# The files the batch groups' model job produces into the group
# directory (REALIZATION-<geology>-<r>/): the 4m includes + geon_data.npz
# from models/gaussian_model_4m.py, plus the derived 3m includes from
# models/make_3m_incs.py. A group whose directory holds all of them has
# its realization already; missing variants reuse it (same seed).
GROUP_MODEL_FILES = (
    "PORO_4m.INC", "PERM_4m.INC", "PORO_3m.INC", "PERM_3m.INC", "geon_data.npz",
)

# Pairwise flow comparisons rendered by the comparison job: (left, right)
# of the three-panel figure; the signed difference is left - right.
# Per case in the discussion set, per (geology, realization) group in
# the batch set.
COMPARISON_PAIRS = [
    ("4m", "3m"),
    ("4m", "linear"),
    ("4m", "no_JF"),
]


def setup_sim_dir(sim_dir: Path, deck: str, includes, decks_dir: Path):
    """Populate one simulation folder with the deck + include files.

    The deck is copied as EQUIL_breakthrough.DATA so its outputs get the
    base name the pipeline's post-processing stages expect.
    """
    sim_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(decks_dir / deck, sim_dir / DECK_FILE)
    for include in includes:
        shutil.copy(decks_dir / include, sim_dir / include)
    shutil.copy(decks_dir / EXIT_SCRIPT, sim_dir / EXIT_SCRIPT)
    return sim_dir


def submit_case(job_base: str, sim_dir: Path, pre_flow_cmd: str,
                repo_root: Path, apptainer_file: Path,
                venv_activate: Path, flow_dependency=None):
    """Submit one simulation's chain; returns (flow_id, ip_id, plots_id).

    The jobs are named <job_base>-flow/-ip/-plots. The flow job runs
    pre_flow_cmd before the simulator -- the discussion set's
    models/make_geon_data.py step (rebuild geon_data.npz from the case's
    include files), or the batch set's copy of the group's generated
    includes + geon_data.npz into the simulation folder -- and is
    optionally chained to the group's model job via flow_dependency.
    """
    flow_wrap = " && ".join([
        pre_flow_cmd,
        " ".join([
            "srun", f"--mpi={SRUN_MPI_PLUGIN}", "apptainer", "exec",
            str(apptainer_file),
            "flow", "--enable-opm-rst-file=true", "--enable-tuning=true",
            "--output-dir=.", DECK_FILE,
        ]),
    ])
    flow_id = submit_job(
        f"{job_base}-flow",
        sim_dir,
        "out.log",
        flow_wrap,
        time_limit=FLOW_TIME_LIMIT,
        single_core=False,
        dependency=flow_dependency,
    )
    if flow_id is None:
        sys.exit(f"Could not parse the flow job id for {job_base}")

    ip_wrap = source_and_call(
        venv_activate,
        repo_root / "submit_invasion_percolation.py",
        ["--simulation", str(sim_dir)],
    )
    ip_id = submit_job(
        f"{job_base}-ip",
        sim_dir,
        "invasion.log",
        ip_wrap,
        time_limit=IP_TIME_LIMIT,
        dependency=f"afterok:{flow_id}",
    )
    if ip_id is None:
        sys.exit(f"Could not parse the ip job id for {job_base}")

    plots_wrap = source_and_call(
        venv_activate,
        repo_root / "submit_plots.py",
        ["--simulation", str(sim_dir)],
    )
    plots_id = submit_job(
        f"{job_base}-plots",
        sim_dir,
        "plots.log",
        plots_wrap,
        time_limit=PLOTS_TIME_LIMIT,
        dependency=f"afterok:{ip_id}",
    )
    if plots_id is None:
        sys.exit(f"Could not parse the plots job id for {job_base}")

    return flow_id, ip_id, plots_id


def submit_model_job(group_base: str, group_dir: Path, geology: str,
                     repo_root: Path, venv_activate: Path):
    """Submit one batch group's model job; returns the job id.

    Draws a fresh geostatistical realization for the group (seed stored
    in geon_data.npz) and derives the 3m includes, both into the group
    directory; the group's four flow jobs copy their inputs from there,
    so every variant runs the same realization.
    """
    model_wrap = " && ".join([
        source_and_call(
            venv_activate,
            repo_root / "models" / "gaussian_model_4m.py",
            [geology, "1", str(group_dir)],
        ),
        source_and_call(
            venv_activate,
            repo_root / "models" / "make_3m_incs.py",
            [str(group_dir)],
        ),
    ])
    return submit_job(
        f"{group_base}-model",
        group_dir,
        "model.log",
        model_wrap,
        time_limit=MODEL_TIME_LIMIT,
    )


def run_comparison_stage(run_dir_raw: str):
    """Worker mode: render the pairwise flow-comparison figures.

    Discussion runs (no REALIZATION-* directories present): one figure
    set per COMPARISON_PAIRS from the run's BATCH-<case>/SIMULATION-0
    folders, named comparison_<A>_vs_<B>_layer_<L>.png. Batch runs: one
    figure set per (geology, realization) group -- detected via the
    REALIZATION-<geology>-<r> group directories -- comparing that
    group's four physics variants, named
    comparison_<geology>-r<r>_<A>_vs_<B>_layer_<L>.png.
    """
    # Imported here so that the submission mode does not need the
    # matplotlib-dependent plot_scripts package.
    from plot_scripts.comparison_plots import plot_flow_comparison
    from plot_scripts.constants import DEFAULT_TOLERANCE

    run_dir = Path(run_dir_raw).resolve()
    groups = sorted(d for d in run_dir.glob("REALIZATION-*") if d.is_dir())
    if not groups:
        cases = {
            name: run_dir / f"BATCH-{name}" / "SIMULATION-0"
            for name, _, _ in DISCUSSION_CASES
        }
        rendered = plot_flow_comparison(run_dir, cases, COMPARISON_PAIRS,
                                        DEFAULT_TOLERANCE)
        if rendered == 0:
            sys.exit("No comparison figures rendered (no case data?)")
        print(f"Done. {rendered} comparison figures in {run_dir}")
        return

    # Batch run: one figure set per group. A group directory whose name
    # does not parse as REALIZATION-<geology>-<r> is skipped with a
    # warning, so the rest still render.
    total = 0
    for group_dir in groups:
        geology, sep, r = group_dir.name[len("REALIZATION-"):].rpartition("-")
        if not sep or not r.isdigit():
            print(f"WARNING: cannot parse {group_dir}; skipping")
            continue
        cases = {
            physics: run_dir / f"BATCH-{geology}-{physics}" / f"SIMULATION-{r}"
            for physics, _, _ in DISCUSSION_CASES
        }
        rendered = plot_flow_comparison(
            run_dir, cases, COMPARISON_PAIRS, DEFAULT_TOLERANCE,
            prefix=f"{geology}-r{r}_",
            group_label=f"{geology}, realization {r}",
        )
        print(f"Group {geology} r{r}: {rendered} figures")
        total += rendered
    if total == 0:
        sys.exit("No comparison figures rendered (no group data?)")
    print(f"Done. {total} comparison figures in {run_dir}")


def run_stats_stage(run_dir_raw: str):
    """Worker mode: write the per-case stats_BATCH-<case>.json files.

    Thin driver over submit_plots.run_stats_stage (the worker behind the
    production stats array tasks): for every BATCH-* directory present in
    the run directory it computes the per-simulation statistics --
    breakthrough steps, plume sizes, layer values, plus the flow and IP
    run times read from out.log and timing.json -- and stores them as
    stats_BATCH-<case>.json in the run directory, where timing_stats.py
    and the batch-level plots look for them. Works for both case sets
    (and any number of realizations per case) since the batch worker
    itself iterates the SIMULATION-* folders.
    """
    # Imported here so that the submission mode does not need the
    # matplotlib/tqdm-dependent plot_scripts package.
    from plot_scripts.constants import DEFAULT_TOLERANCE
    from submit_plots import run_stats_stage as write_batch_stats

    run_dir = Path(run_dir_raw).resolve()
    # write_batch_stats stores its JSON in the current working directory
    # (the SLURM job's --chdir is the run directory); chdir so a manual
    # call from elsewhere lands the files in the same place.
    os.chdir(run_dir)
    batch_dirs = sorted(d for d in run_dir.glob("BATCH-*") if d.is_dir())
    if not batch_dirs:
        sys.exit(f"No BATCH-* folders found in {run_dir}")
    for batch_dir in batch_dirs:
        write_batch_stats(str(batch_dir), DEFAULT_TOLERANCE)


def write_job_graph(run_dir: Path, chains, skipped, comparison_id, flow_ids,
                    stats_id, ip_ids):
    """Print and store the submitted job ids and their dependencies."""
    lines = [
        "Job graph (submitted by submit_discussion.py)",
        f"Run directory: {run_dir}",
        "",
    ]
    for label, (job_base, flow_id, ip_id, plots_id) in chains.items():
        if ip_id is None:
            # Single-job entry: a batch group's model job.
            lines.append(f"{label}: model {flow_id}")
            continue
        lines += [
            f"{label}:",
            f"  {job_base}-flow:  {flow_id}",
            f"  {job_base}-ip:    {ip_id} (afterok: {flow_id})",
            f"  {job_base}-plots: {plots_id} (afterok: {ip_id})",
        ]
    if skipped:
        lines += ["", "Skipped (output already present): " + ", ".join(skipped)]
    if comparison_id is not None:
        dep = "afterok: " + ":".join(str(i) for i in flow_ids) if flow_ids \
            else "no dependencies (all case output already on disk)"
        lines += ["", f"comparison: {comparison_id} ({dep})"]
    if stats_id is not None:
        dep = "afterok: " + ":".join(str(i) for i in ip_ids) if ip_ids \
            else "no dependencies (all case output already on disk)"
        lines += [f"stats: {stats_id} ({dep})"]

    text = "\n".join(lines)
    print()
    print(text)

    graph_path = run_dir / "job-graph.txt"
    with open(graph_path, "w") as f:
        f.write(text + "\n")
    print(f"\nSaved job graph: {graph_path}")
    print("Monitor: squeue -u $USER | logs: BATCH-<case>/SIMULATION-<i>/"
          "{out,invasion,plots}.log; REALIZATION-*/model.log; "
          "comparison.log, stats.log in the run dir")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "run_dir",
        nargs="?",
        metavar="RUN_DIR",
        default=None,
        help="run directory to create (default: ./discussion_runs); point "
             "it at the cluster work area, each case writes ~7 GiB",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="submit simulations whose folder already contains flow "
             "output (e.g. a previously aborted launch); for --batches "
             "this also draws a fresh realization (new seed) per rerun",
    )
    parser.add_argument(
        "--batches",
        action="store_true",
        dest="batches",
        help="run the five production geological configurations "
             "(sand_100, layered_70_30, layered_90_10, stable_70_30, "
             "stable_90_10) with --nsimulations N realizations each, every "
             "realization running all four physics variants (4m, 3m, "
             "linear, no_JF) on one shared generated realization, with "
             "the comparison pairs rendered per realization",
    )
    parser.add_argument(
        "--nsimulations",
        type=int,
        metavar="N",
        default=1,
        help="with --batches: number of realizations (seeds) per geology, "
             "each a group of four parallel physics chains "
             "(default: 1)",
    )
    parser.add_argument(
        "--comparison-stage",
        metavar="RUN_DIR",
        dest="comparison_stage",
        help="worker mode: render the pairwise flow-comparison figures "
             "for the run's cases",
    )
    parser.add_argument(
        "--stats-stage",
        metavar="RUN_DIR",
        dest="stats_stage",
        help="worker mode: compute the per-case statistics JSONs "
             "(stats_BATCH-<case>.json) into the run directory",
    )
    args = parser.parse_args()

    worker_modes = [m for m in (args.comparison_stage, args.stats_stage)
                    if m is not None]
    if worker_modes:
        if args.run_dir is not None:
            parser.error("RUN_DIR and the worker modes are mutually exclusive")
        if len(worker_modes) > 1:
            parser.error("--comparison-stage and --stats-stage are "
                         "mutually exclusive")
        if args.comparison_stage is not None:
            run_comparison_stage(args.comparison_stage)
        else:
            run_stats_stage(args.stats_stage)
        return

    if args.nsimulations != 1 and not args.batches:
        parser.error("--nsimulations requires --batches (the discussion "
                     "cases have one fixed realization each)")
    if args.nsimulations < 1:
        parser.error("--nsimulations must be at least 1")

    repo_root = Path(__file__).resolve().parent
    run_dir = Path(args.run_dir or "discussion_runs").resolve()

    decks_dir = repo_root / "discussion_plots"
    apptainer_file = repo_root / "opmflow.sif"
    venv_activate = repo_root / "venv/bin/activate"

    # Both case sets run the discussion decks (the four physics variants),
    # so the deck/include checks are common; the model scripts differ.
    missing = [
        str(path)
        for path in (
            apptainer_file,
            venv_activate,
            decks_dir,
            decks_dir / EXIT_SCRIPT,
        )
        if not path.exists()
    ]
    missing += [
        str(decks_dir / deck) for _, deck, _ in DISCUSSION_CASES
        if not (decks_dir / deck).is_file()
    ]
    missing += [
        str(decks_dir / include)
        for _, _, includes in DISCUSSION_CASES
        for include in includes
        if not (decks_dir / include).is_file()
    ]
    missing += [
        str(path)
        for path in (
            repo_root / "models" / "make_3m_incs.py",
            *((
                repo_root / "models" / "gaussian_model_4m.py",
            ) if args.batches else (
                repo_root / "models" / "make_geon_data.py",
            ))
        )
        if not path.is_file()
    ]
    if missing:
        sys.exit("Missing files:\n  " + "\n  ".join(missing))

    print(f"Run directory: {run_dir}")

    # One three-job chain per simulation; every chain is submitted at once
    # and the cases/groups run in parallel, each stage starting as soon as
    # its own simulation's upstream stage has finished.
    chains = {}
    skipped = []
    if args.batches:
        for geology in BATCH_CASES:
            for r in range(args.nsimulations):
                group = f"{geology}-r{r}"
                group_dir = run_dir / f"REALIZATION-{geology}-{r}"
                group_dir.mkdir(parents=True, exist_ok=True)
                have_model = all((group_dir / f).is_file()
                                 for f in GROUP_MODEL_FILES)
                sim_dirs = {}
                missing_sims = []
                for physics, deck, includes in DISCUSSION_CASES:
                    sim_dir = setup_sim_dir(
                        run_dir / f"BATCH-{geology}-{physics}" / f"SIMULATION-{r}",
                        deck, includes, decks_dir,
                    )
                    sim_dirs[physics] = (sim_dir, deck, includes)
                    if not (sim_dir / f"{DECK_BASENAME}.UNRST").exists():
                        missing_sims.append(physics)
                if not missing_sims and not args.force:
                    print(f"  {group}: skipped, all four variants have "
                          "flow output (use --force to relaunch)")
                    skipped.append(group)
                    continue
                model_id = None
                if args.force or not have_model:
                    model_id = submit_model_job(group, group_dir, geology,
                                                repo_root, venv_activate)
                    if model_id is None:
                        sys.exit(f"Could not parse the model job id for {group}")
                    chains[group] = (f"{group}-model", model_id, None, None)
                    print(f"  {group}: model {model_id}")
                for physics, (sim_dir, deck, includes) in sim_dirs.items():
                    if physics not in missing_sims and not args.force:
                        continue
                    # Fetch the group's shared realization into the
                    # simulation folder: the INCs this deck references
                    # (4m or 3m) and the geon_data.npz of the facies map.
                    copy_items = [inc for inc in includes
                                  if inc.endswith(".INC")] + ["geon_data.npz"]
                    pre_flow = " ".join(
                        ["cp", *[str(group_dir / item) for item in copy_items], "."]
                    )
                    flow_id, ip_id, plots_id = submit_case(
                        f"{group}-{physics}", sim_dir, pre_flow,
                        repo_root, apptainer_file, venv_activate,
                        flow_dependency=(f"afterok:{model_id}"
                                         if model_id is not None else None),
                    )
                    chains[f"{group}/{physics}"] = (
                        f"{group}-{physics}", flow_id, ip_id, plots_id,
                    )
                    print(f"  {group}/{physics}: flow {flow_id} -> ip {ip_id} "
                          f"-> plots {plots_id}")
    else:
        for name, deck, includes in DISCUSSION_CASES:
            sim_dir = setup_sim_dir(
                run_dir / f"BATCH-{name}" / "SIMULATION-0",
                deck, includes, decks_dir,
            )
            unrst = sim_dir / f"{DECK_BASENAME}.UNRST"
            if unrst.exists() and not args.force:
                print(f"  {name}: skipped, {unrst} exists (use --force to launch)")
                skipped.append(name)
                continue
            # The discussion model step: rebuild geon_data.npz from the
            # case's (fixed, hand-picked) PERM/PORO include files.
            pre_flow = source_and_call(
                venv_activate,
                repo_root / "models" / "make_geon_data.py",
                [str(sim_dir)],
            )
            flow_id, ip_id, plots_id = submit_case(
                name, sim_dir, pre_flow,
                repo_root, apptainer_file, venv_activate,
            )
            chains[name] = (name, flow_id, ip_id, plots_id)
            print(f"  {name}: flow {flow_id} -> ip {ip_id} -> plots {plots_id}")

    # Batch mode inserts single-job entries for the groups' model jobs
    # (job_base, model_id, None, None -- distinguished by the None ip id,
    # like in the job graph); the comparison and stats dependencies below
    # only want the actual flow/ip job ids.
    flow_ids = [ids[1] for ids in chains.values() if ids[2] is not None]
    ip_ids = [ids[2] for ids in chains.values() if ids[2] is not None]

    # The pairwise flow comparisons need only the flow output, so they are
    # chained to the submitted flow jobs (afterok on all of them) and not
    # to the IP/plots jobs; the cases/groups skipped by the guard already
    # have their flow output on disk. Without any submitted flow job (fully
    # populated run directory) the comparison is submitted on its own,
    # regenerating the figures from the existing output. The worker
    # renders the COMPARISON_PAIRS per case (discussion set) or per
    # (geology, realization) group (batch set).
    comparison_wrap = source_and_call(
        venv_activate,
        Path(__file__).resolve(),
        ["--comparison-stage", str(run_dir)],
    )
    comparison_id = submit_job(
        "discussion-comparison",
        run_dir,
        "comparison.log",
        comparison_wrap,
        time_limit=PLOTS_TIME_LIMIT,
        dependency=(
            "afterok:" + ":".join(str(i) for i in flow_ids)
            if flow_ids else None
        ),
    )
    if comparison_id is None:
        sys.exit("Could not parse the comparison job id")

    # The statistics need the flow and IP output but not the figures, so
    # the stats job is chained to the IP jobs (afterok on all of them)
    # and runs in parallel with the plots jobs; like the comparison job
    # it is submitted on its own when every simulation was skipped, so a
    # rerun without --force regenerates the JSONs from the existing output.
    stats_wrap = source_and_call(
        venv_activate,
        Path(__file__).resolve(),
        ["--stats-stage", str(run_dir)],
    )
    stats_id = submit_job(
        "discussion-stats",
        run_dir,
        "stats.log",
        stats_wrap,
        time_limit=PLOTS_TIME_LIMIT,
        dependency=(
            "afterok:" + ":".join(str(i) for i in ip_ids)
            if ip_ids else None
        ),
    )
    if stats_id is None:
        sys.exit("Could not parse the stats job id")

    if not chains:
        extras = "the comparison and stats jobs" if comparison_id is not None \
            else "the stats job"
        print(f"No chains submitted (output already present; --force to "
              f"relaunch); submitted only {extras}")
    write_job_graph(run_dir, chains, skipped, comparison_id, flow_ids,
                    stats_id, ip_ids)


if __name__ == "__main__":
    main()
