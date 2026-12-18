"""Flow simulations submitted through SLURM.

Usage (from the repository root):
    python3 submit_runs.py [CONFIG]

    CONFIG defaults to ./config.yaml. For every experiment in the config,
    creates BATCH-<name>/SIMULATION-<i>/ from the experiment's input file
    directory, copies the model script into the batch directory, and
    submits one SLURM array job whose task <i> generates the model
    (geone) and runs OPM Flow inside the apptainer image until the
    autonomous breakthrough exit stops it. Logs:
    BATCH-<name>/SIMULATION-<i>/out.log.
"""

import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

from common import SRUN_MPI_PLUGIN, load_config, parse_experiments, submit_job


# Resource request for the flow jobs (edit to taste).
TIME_LIMIT = "48:00:00"


def validate_paths(input_file_dir: Path, model_script: Path):
    if not input_file_dir.is_dir():
        raise FileNotFoundError(f"Simulation directory not found: {input_file_dir}")

    if not model_script.is_file():
        raise FileNotFoundError(f"Model script not found: {model_script}")


def ensure_work_link(repo_root: Path, run_base_dir: Path):
    """Keep the convenience symlink <repo_root>/work -> run_base_dir, so
    that the run output can be reached from the repository, e.g.
    ./work/RUN-*/BATCH-*/SIMULATION-*/."""
    work_link = repo_root / "work"

    if work_link.is_symlink():
        if work_link.resolve() != run_base_dir:
            print(
                f"WARNING: {work_link} points to {work_link.resolve()}, "
                f"not to {run_base_dir}"
            )
    elif work_link.exists():
        print(
            f"WARNING: {work_link} exists and is not a symlink; leaving it in place"
        )
    else:
        work_link.symlink_to(run_base_dir)
        print(f"Created symlink {work_link} -> {run_base_dir}")


def create_run(config_path: Path, repo_root: Path):
    """Read the config, create the RUN directory, copy the config into it.

    Returns (config, run_dir).
    """
    config_path = config_path.resolve()

    try:
        config = load_config(config_path)
    except Exception as e:
        raise RuntimeError(f"Failed to read configuration {config_path}") from e

    # Base directory under which the RUN-* directories are created.
    # Optional top-level 'run_base_dir' in the config; default: the
    # directory submit_runs.py is invoked from (previous behaviour).
    run_base_dir_raw = config.get("run_base_dir")
    if run_base_dir_raw is None:
        run_base_dir = Path(".").resolve()
    elif isinstance(run_base_dir_raw, str):
        run_base_dir = Path(run_base_dir_raw).expanduser().resolve()
        run_base_dir.mkdir(parents=True, exist_ok=True)
        ensure_work_link(repo_root, run_base_dir)
    else:
        raise ValueError("'run_base_dir' in config must be a path string")

    # Create RUN directory (a collision with an existing directory is fatal)
    run_dir = run_base_dir / f"RUN-{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    try:
        run_dir.mkdir(parents=True)
    except FileExistsError as e:
        raise RuntimeError(f"Run directory already exists: {run_dir}") from e

    print(f"Run directory: {run_dir}")

    # Copy config into the run directory, always as config.yaml: the
    # post-processing stages read the run's config.yaml copy, so the
    # pipeline works whatever the source config file was called.
    shutil.copy(config_path, run_dir / "config.yaml")

    return config, run_dir


def launch_simulations(
    batch_dir: Path,
    input_file_dir: Path,
    model_script: Path,
    apptainer_file: Path,
    venv_activate: Path,
    nsimulations,
    job_name,
):
    """Prepare one batch and submit its flow array job; returns the job id."""
    shutil.copy(model_script, batch_dir / "model.py")
    for task_id in range(nsimulations):
        shutil.copytree(input_file_dir, batch_dir / f"SIMULATION-{task_id}")

    workdir = batch_dir / "SIMULATION-${SLURM_ARRAY_TASK_ID}"

    cmds = [
        [
            "pwd",
        ],
        [
            "source",
            str(venv_activate),
        ],
        [
            "python3",
            str(Path(os.path.relpath(batch_dir / "model.py", batch_dir))),
            job_name,
            "1",
            str(Path(os.path.relpath(workdir, batch_dir))),
        ],
        [
            "srun",
            f"--mpi={SRUN_MPI_PLUGIN}",
            "apptainer",
            "exec",
            str(apptainer_file),
            "flow",
            "--enable-opm-rst-file=true",
            "--enable-tuning=true",
            f"--output-dir={Path(os.path.relpath(workdir, batch_dir))}",
            str(
                Path(os.path.relpath(workdir / "./EQUIL_breakthrough.DATA", batch_dir))
            ),
        ],
    ]

    cmd = " && ".join(" ".join(cmd) for cmd in cmds)

    return submit_job(
        job_name,
        batch_dir,
        "SIMULATION-%a/out.log",
        cmd,
        time_limit=TIME_LIMIT,
        array_last=nsimulations - 1,
        single_core=False,
    )


def submit_flow_arrays(config, run_dir: Path, repo_root: Path):
    """Create the batch directories and submit one flow array job per
    experiment. Returns {experiment name: job id}.
    """
    venv_activate = repo_root / "venv/bin/activate"

    experiments = parse_experiments(config, run_dir, require_batch_dirs=False)

    job_ids = {}
    for (name, nsimulations, batch_dir), exp in zip(
        experiments, config["experiments"]
    ):
        try:
            input_file_dir = Path(
                exp.get("input_file_dir", "./opmflow-input-file/")
            ).resolve()

            if "model_script" not in exp:
                raise ValueError("Each experiment must set 'model_script'")

            model_script = Path(exp["model_script"]).resolve()

            validate_paths(input_file_dir, model_script)
        except Exception as e:
            raise RuntimeError(
                f"Failed to parse configuration for experiment '{name}'"
            ) from e

        batch_dir.mkdir(parents=True)

        apptainer_file = repo_root / "opmflow.sif"
        if not apptainer_file.is_file():
            raise FileNotFoundError(f"Could not find apptainer file {apptainer_file}")

        job_ids[name] = launch_simulations(
            batch_dir,
            input_file_dir,
            model_script,
            apptainer_file,
            venv_activate,
            nsimulations,
            name,
        )
    return job_ids


def main():
    repo_root = Path(__file__).resolve().parent

    config_path = Path("config.yaml")

    if len(sys.argv) > 1:
        config_path = Path(sys.argv[1])

    config, run_dir = create_run(config_path, repo_root)
    submit_flow_arrays(config, run_dir, repo_root)


if __name__ == "__main__":
    main()
