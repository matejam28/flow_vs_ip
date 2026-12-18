# CO2 breakthrough simulations

Monte-Carlo benchmark runs of buoyancy-driven CO2 migration in a storage
reservoir. Each SLURM array task generates one geological realization,
simulates it with OPM Flow until the CO2 plume reaches the **top reservoir
layer** ("breakthrough"), and the results are post-processed with invasion
percolation and statistics plots.

The simulations terminate **autonomously at breakthrough**: an embedded
Python script checks the restart file during the run and stops flow once
the plume arrives in the top layer, so no simulated time is wasted after
the event of interest (details below).

## Repository layout

| Path | Purpose |
|---|---|
| `config.yaml` | Experiment definitions (name, number of realizations, model script) and the optional `run_base_dir` (below) |
| `submit_runs.py` | Submits one SLURM array job per experiment; each task copies `opmflow-input-file/` into `SIMULATION-<task>`, runs the model script, then runs `flow` in the container |
| `submit_all.py` | Whole pipeline in one command: flow → invasion percolation → plots, chained with SLURM `--dependency` (details below) |
| `work` | Symlink to the run output area (`run_base_dir`), created by `submit_runs.py` — e.g. `work/RUN-*/BATCH-*/SIMULATION-*/` |
| `opmflow-input-file/` | Flow deck (`EQUIL_breakthrough.DATA`), `SGWFN_table.dat`, and the PYACTION script `breakthrough_exit.py` |
| `opmflow.sif` | Apptainer image with OPM Flow 2026.04 (embedded Python support). **Not committed** (GitHub rejects files > 100 MB): build it from `opmflow-python.def` — see the container section below |
| `opmflow-python.def` | Definition file used to build `opmflow.sif` |
| `models/` | Geostatistical realization script (`gaussian_model_4m.py`): one parameter set per experiment (correlation length and facies proportions) selected by the experiment name passed in the job wrap; draws its seed in place with Python's `random` and writes `PORO_4m.INC` / `PERM_4m.INC` for the deck (the seed is stored in each realization's `geon_data.npz`) |
| `submit_invasion_percolation.py` | Post-processing stage 1: invasion percolation on the breakthrough state; reads the run's `config.yaml` and submits one SLURM array job per batch |
| `submit_plots.py` | Post-processing stage 2: all plots/statistics (`--plots` selects individual plots); reads the run's `config.yaml` and submits per-simulation array jobs, a stats array job (one task per batch, writing `stats_BATCH-<name>.json`, which carries each simulation's flow and IP run timings), and one job per batch-level plot |
| `common.py` | Shared plumbing imported by the submission scripts: config reading/validation, the sbatch submission helper (captures job ids, supports `--dependency`), and the constants used by more than one stage |
| `plot_scripts/` | Plotting library used by `submit_plots.py`: `constants.py` (stage constants), `data.py` (per-simulation loading, breakthrough search, statistics, stats JSON), `simulation_plots.py` (per-simulation figures), `batch_plots.py` (batch-level plots and their `--plots` registry) |

## Usage

Simulation output is large (several GB per realization) and belongs on the
cluster work area, not in the home directory. The optional top-level
`run_base_dir` in `config.yaml` controls where the `RUN-*/` directories
are created:

```yaml
# an absolute path on your cluster's work filesystem (created if needed);
# unset: RUN-*/ is created in the directory submit_runs.py is invoked from
run_base_dir: "/path/to/your/work-area/"
```

`submit_runs.py` creates the directory if needed and keeps a convenience
symlink `work -> <run_base_dir>` at the repository root, so the runs can
be reached as `work/RUN-*/BATCH-*/SIMULATION-*/` from here. Without
`run_base_dir`, the previous behaviour applies (`RUN-*/` in the current
directory, no symlink).

```bash
# The whole pipeline in one command: flow → invasion percolation → plots,
# chained with SLURM --dependency so it runs unattended.
python3 submit_all.py config.yaml
```

`submit_all.py` creates the `RUN-*/` directory (copying the config into it
as `config.yaml`) and submits the three stages as one dependency chain:

* **flow**: one array job per batch (no dependencies) — the head of the chain;
* **invasion percolation**: one array job per batch, each chained to *its own
  batch's* flow job with `--dependency=afterany`, so a batch's IP starts as
  soon as that batch's flow runs have finished;
* **plots**: the per-simulation plot arrays (each chained to its batch's IP
  job), the stats array job (chained to all IP jobs), and one job per
  batch-level plot (chained to the stats job), all as documented below.

`afterany` everywhere (not `afterok`): a failed task makes the downstream
stage skip its part (e.g. the plots stage skips batches without a stats
file, with a warning) instead of blocking the whole chain. The submitted
job ids and their dependencies are printed and written to
`RUN-*/job-graph.txt`.

The stages can still be submitted manually — e.g. to re-run only the
post-processing on a finished run, or to watch each stage's output as it
happens:

```bash
# 1. submit all experiments from config.yaml
python3 submit_runs.py config.yaml

# 2. after the flow runs have finished: invasion percolation
#    (one array job per batch; logs: BATCH-*/SIMULATION-*/invasion.log)
python3 submit_invasion_percolation.py work/RUN-<timestamp>

# 3. after the invasion percolation has finished: plots / statistics
#    (per-simulation array jobs per batch; a stats array job computing
#    each batch's statistics into RUN-*/stats_BATCH-*.json; then one job
#    per batch-level plot, chained to the stats job with --dependency,
#    writing the batch/cross-batch outputs into the RUN directory;
#    logs: BATCH-*/SIMULATION-*/plots.log, RUN-*/stats-<i>.log,
#    RUN-*/plots-<plot>.log)
python3 submit_plots.py work/RUN-<timestamp>
```

Both post-processing scripts read the batch list from the run's own
`config.yaml` copy, so `RUN_DIR` can be given through the `work` symlink
or the real path behind it — the submitted jobs run with the
batch directory as working directory, so the output files do not depend on
how `RUN_DIR` was spelled.

To redo the post-processing of a single realization (e.g. after re-running
a flow simulation), use the worker modes from inside the batch directory:

```bash
# <repo> below is wherever you cloned this repository; the worker modes
# take absolute paths, so the scripts can be called from the run area
cd work/RUN-<timestamp>/BATCH-layered_70_30
python3 <repo>/submit_invasion_percolation.py --simulation SIMULATION-3
python3 <repo>/submit_plots.py --simulation SIMULATION-3 --plots slice,3d
# then refresh that batch's statistics and the batch-level outputs
# (the stats files live in the RUN directory, so run from there):
cd <repo>/work/RUN-<timestamp>
python3 <repo>/submit_plots.py --stats-stage BATCH-layered_70_30
python3 <repo>/submit_plots.py --batch-stage . --plots all
# or simply re-submit the whole plots stage from the repository root:
# python3 submit_plots.py work/RUN-<timestamp>
```

The plots stage submits three kinds of jobs with one command: the
per-simulation array jobs (one per batch), a **stats array job** whose
tasks each load only their own batch's simulations and write the
statistics to `stats_BATCH-<name>.json` in the RUN directory, and **one
job per selected batch-level plot**, which starts automatically once the
stats job has terminated (`--dependency=afterany`) and renders from the
JSON files — so the statistics are computed once, in parallel per batch,
rather than serially by every plot job. The batch-level outputs
(`boxplot_ip_flow.png`, `violin_flow_ip.png`, `tot_sgas_at_bt_box.png`,
`invaded_cells_all_cases.csv`, `sgas_stats_<batch>.txt`,
`sgas_stats_all.txt`) always cover all batches of the run and follow the
same case order (the 100% sand case last); `invaded_cells_<batch>.csv`
additionally keeps each batch's data in its own file. A batch whose stats
task failed is skipped in the batch-level plots with a warning; if the
stats files are missing altogether (e.g. a manual `--batch-stage` run),
the statistics are recomputed from the simulation output directly.
Simulations without a flow breakthrough (e.g. a run that exited before
the plume arrived) are excluded from the flow statistics with a warning
and do not break the batch plots.

Storage notes: work areas on HPC systems are typically quota-limited and
**not backed up** — check your cluster's policy and copy anything you
cannot afford to lose (plots, paper data) elsewhere. Rough sizing: ~5.7
MB per restart file, ≈ 3.5 GB per realization for a run that exits in
phase 1 (≈ 9 GB if it never breaks through). If you build `opmflow.sif`
on a cluster, build it on local scratch and move it back — container
builds fail on network filesystems.

Cluster-specific knobs live in `common.py`: `SLURM_PARTITION` (the
partition every job is submitted to) and `SRUN_MPI_PLUGIN` (the MPI
plugin `srun` uses for the flow jobs) — edit both to match your system.

## Breakthrough exit during the simulation

`EQUIL_breakthrough.DATA` contains a `PYACTION` keyword that makes OPM Flow
run `opmflow-input-file/breakthrough_exit.py` at the end of every successful
timestep, through flow's embedded Python interpreter.

1. The embedded environment does not expose cell saturations directly, so
   the script reads the `SGAS` array of the latest report step from
   `EQUIL_BREAKTHROUGH.UNRST` — the **same restart data the
   post-processing uses** to define breakthrough.
2. The condition is identical to `find_breakthrough_step` in
   `plot_scripts/data.py`: any cell in the top layer (k=1) with
   `SGAS > 1e-2`. Cells removed by `MINPV` (reported by the grid as
   inactive) are excluded, exactly like the post-processing's
   region-based selection.
3. On breakthrough the script inserts the `EXIT` keyword; flow stops
   cleanly at the start of the next report step (exit code 0, SLURM jobs
   complete normally) after writing the current report step's restart and
   summary output.
4. The check runs once per report step and never raises: any problem with
   the check is logged once and the check disables itself, so the worst
   case is exactly a full-schedule run.

Because the run always continues until the restart containing the
breakthrough state has been written, the post-processing — which locates
the breakthrough by scanning the restart steps backwards from the last
one (first step of the final contiguous invasion) — is unaffected by the
early exit.

## Time schedule

The `SCHEDULE` section is built for autonomous breakthrough runs and has
three phases (see the comments in the deck for details):

| Phase | Simulated time | Report steps | Internal timestep |
|---|---|---|---|
| 1 — fine, fixed | day 0 → 11.4 | 0.0001 d → 0.05 d | = report step (minutes-scale in the expected breakthrough window) |
| 2 — adaptive, error-capped | day 11.4 → 376.4 | 1 d | chosen automatically by flow, hard-capped at **0.05 d** via `TUNING(TSMAXZ)` |
| 3 — coarse fallback | → ~27.5 years | 10–50 d | large steps; only reached if breakthrough never occurs |

Phase 1 resolves the initial out-of-equilibrium transient and gives
fine-grained breakthrough detection where breakthrough is expected. Phase 2
lets flow's built-in adaptive time stepping (pid + Newton-iteration
controller) choose the timestep — it grows the step automatically after
successful steps and chops it on convergence trouble — but never beyond
the 0.05-day accuracy cap, while restart output stays at the 1-day report
step cadence. Verified with the production container: the timestep ramps
0.0001 → 0.05 d automatically and never exceeds the cap.

Restart files are written at **every report step** and all are kept
(`RPTRST 'BASIC=2'` means "every report time, all kept" in OPM Flow), so
the breakthrough detection granularity equals the report step length.
Each restart is ~5.7 MB on this grid (phase 1 ≈ 3.5 GB, phase 2 ≈
2.1 GB/year per realization).

Two things to know:

* The `TUNING` keyword is only honored because `submit_runs.py` starts flow
  with `--enable-tuning=true`. Without the flag, `TUNING` is ignored and
  phase 2 degrades gracefully to 1-day timesteps (verified: no error, just
  coarser).
* All eight `TUNING` items are given explicitly in the deck. Enabling
  `TUNING` also activates the ECLIPSE defaults (e.g. `TSMINZ = 0.1 days`),
  which would abort the fine and chopped timesteps of phase 1.

## Container (`opmflow.sif`)

The image is **not committed** (GitHub rejects files above 100 MB);
build it once from the definition file:

```
apptainer build opmflow.sif opmflow-python.def
```

It is built from the digest-pinned `openporousmedia/opmreleases` image
(flow 2026.04). The stock image ships flow **built with** embedded
Python support but
**without** the `python3-opm-common` package — without it, any deck
containing `PYACTION` is rejected during input loading (`Problem with
keyword PYACTION ... std::exception`), so every job would fail. The
definition file adds the package, pinned to `2026.04-1~noble` to match the
flow release in the image: an unpinned install pulls the newest OPM release
from the PPA, and apt then *removes* `libopm-simulators-bin` — the package
containing the `flow` binary — to resolve the resulting dependency
conflict (this is what breaks a naive rebuild). `--no-remove` makes the
build fail loudly instead, and the `%test` section checks `flow` and the
Python bindings at build time.

If a flow build compiled without Python support is ever used, `PYACTION`
is a hard input error ("This version of flow is built without support for
Python") — remove the `PYACTION` block from the deck to run without the
early exit.
