"""Shared configuration, SLURM submission, and model constants.

Imported by submit_runs.py, submit_invasion_percolation.py, submit_plots.py
and submit_all.py: one definition of the config.yaml reading/validation, one
sbatch submission helper that captures the job id and supports --dependency
(so stages can be chained), and the constants that more than one stage
needs. Stage-specific policy (time limits, job names, log paths) stays in
the stage scripts; only the plumbing lives here.
"""

import re
import subprocess
from pathlib import Path

import yaml

# -------------------------------------------------
# MODEL / RUN CONSTANTS (needed by more than one stage)
# -------------------------------------------------
NUM_LAYERS = 10
TOP_LAYER_INDEX = 0

DECK_BASENAME = "EQUIL_BREAKTHROUGH"

SIGMA = 0.025
THETA = 0.0

# -------------------------------------------------
# CLUSTER-SPECIFIC KNOBS (edit to match your system)
# -------------------------------------------------
# The partition every job is submitted to, and the MPI plugin srun uses
# for the flow jobs (see submit_runs.py / submit_discussion.py).
SLURM_PARTITION = "CPUQ"
SRUN_MPI_PLUGIN = "pmix"


def load_config(config_path: Path):
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Config must be a mapping with an 'experiments' list")

    if "experiments" not in config or not isinstance(config["experiments"], list):
        raise ValueError("Config must contain a list of 'experiments'")

    return config


def parse_experiments(config, run_dir: Path, require_batch_dirs: bool = True):
    """Validate the run's experiments; return [(name, nsimulations, batch_dir)].

    With require_batch_dirs=True (the default) the batch directories must
    exist: the caller post-processes the output of a finished submit_runs.py
    invocation. submit_runs.py itself passes False because it creates the
    batch directories as it goes.
    """
    experiments = []
    for exp in config["experiments"]:
        name = exp.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each experiment must have a non-empty 'name'")

        try:
            nsimulations = exp.get("nsimulations", 10)

            if not isinstance(nsimulations, int) or isinstance(nsimulations, bool):
                raise TypeError("'nsimulations' in experiment must be an integer")

            if nsimulations < 1:
                raise ValueError(
                    "'nsimulations' in experiment must be greater than zero"
                )
        except Exception as e:
            raise RuntimeError(
                f"Failed to parse configuration for experiment '{name}'"
            ) from e

        batch_dir = run_dir / f"BATCH-{name}"
        if require_batch_dirs and not batch_dir.is_dir():
            raise FileNotFoundError(
                f"Batch directory not found: {batch_dir} (experiment '{name}')"
            )

        experiments.append((name, nsimulations, batch_dir))
    return experiments


def submit_job(job_name: str, chdir: Path, log_rel_path: str, wrap_cmd: str,
               time_limit: str, array_last=None, dependency=None,
               single_core=True):
    """Submit one SLURM job and return its job id.

    single_core=True (the default) adds the one-core flags used by the
    post-processing stages (--cpus-per-task=1, OMP_NUM_THREADS=1); the flow
    simulations pass False and get exactly the argument list they always
    had. dependency is appended verbatim to --dependency when given; a
    submitted dependency also gets --kill-on-invalid-dep=yes, so a job whose
    dependency can never be satisfied is killed instead of pending forever.

    Returns the job id printed by sbatch (None if it cannot be parsed).
    """
    argv = [
        "sbatch",
        f"--chdir={chdir}",
    ]
    if array_last is not None:
        argv.append(f"--array=0-{array_last}")
    argv += [
        f"--job-name={job_name}",
        f"--partition={SLURM_PARTITION}",
        f"--time={time_limit}",
        "--ntasks-per-core=1",
    ]
    if single_core:
        argv += [
            "--cpus-per-task=1",
            "--export=ALL,OMP_NUM_THREADS=1",
        ]
    if dependency is not None:
        argv.append(f"--dependency={dependency}")
        # Kill the job when its dependency can never be satisfied (e.g. the
        # upstream job was cancelled, or its id has been purged from the
        # SLURM database) instead of leaving it pending forever with reason
        # DependencyNeverSatisfied.
        argv.append("--kill-on-invalid-dep=yes")
    argv += [
        f"--output={log_rel_path}",
        f"--error={log_rel_path}",
        "--wrap",
        wrap_cmd,
    ]
    result = subprocess.run(argv, check=True, text=True, capture_output=True)
    print(result.stdout, end="")
    match = re.search(r"Submitted batch job (\d+)", result.stdout)
    return int(match.group(1)) if match else None


def source_and_call(venv_activate: Path, script_path: Path, worker_args, pre=None):
    """Build the wrapped command string for a submitted job.

    pre is an optional shell snippet (e.g. an array variable definition)
    prepended before the venv activation.
    """
    cmds = []
    if pre is not None:
        cmds.append(pre)
    cmds += [
        [
            "source",
            str(venv_activate),
        ],
        ["python3", str(script_path)] + worker_args,
    ]
    return " && ".join(" ".join(cmd) for cmd in cmds)
