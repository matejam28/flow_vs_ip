"""Reconstruct geon_data.npz from a simulation's PERM/PORO include files.

Usage:
    python3 make_geon_data.py SIMULATION_DIR [--force]

The discussion runs use pre-generated include files (one fixed geological
realization) instead of running models/gaussian_model_4m.py, so their
simulation folders lack the geon_data.npz the model script would have
written -- and that the slice plots read the `facies` array from (the gray
facies overlay and the black contour lines in the layer plots). This script
rebuilds that file from the includes, without changing the geology they
encode:

- facies: the model's sand (mean log10 K = -12, i.e. ~1013 mD) and silt
  (mean log10 K = -19, i.e. ~1e-4 mD) modes are separated by seven orders
  of magnitude, so the facies map is recovered exactly by thresholding
  PERMX. The cutoff sits mid-gap; the script refuses to guess if the two
  modes are not clearly separated, and handles single-facies (100% sand)
  models, which have no silt cells at all.
- poro: the printed PORO values round-trip bit-for-bit into the array the
  model script stores.
- perm: log10(PERMX * mD->m2), i.e. the log10 m2 field the model script
  stores, up to the pow/log10 round trip.

The result matches what gaussian_model_4m.py itself would have written,
except that seed/nthreads are not stored (the includes predate the
pipeline and their seed was not recorded) -- nothing in the pipeline
reads those keys. An existing geon_data.npz that carries a `seed` key (a
genuine model-script output) is never overwritten unless --force is
given; a file without one (written by an earlier run of this script) is
regenerated silently.

The include layout written by the model script is expected: PORO / PERMX
blocks whose first 100*100*10 values are the 10 geostatistical model
layers, followed by the CO2-layer cells (PORO 0.5, PERMX 10000 mD)
appended for the flow grid; anything else is an error.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

# Geostatistical model grid in gaussian_model_4m.py (the flow grid's CO2
# layers below it are appended separately and are not part of the model).
MODEL_NX, MODEL_NY, MODEL_NZ = 100, 100, 10
MODEL_CELLS = MODEL_NX * MODEL_NY * MODEL_NZ

# CO2-layer cell values the model script appends for the flow grid.
CO2_PERM_MD = 10000.0
CO2_PORO = 0.5

# mD -> m2, the conversion gaussian_model_4m.py writes PERMX with.
MD_TO_M2 = 9.869233e-16

# Facies cutoff: geometric mean of the two model modes' mean permeabilities
# (10**-12 m2 and 10**-19 m2 -> ~1013 mD and ~1e-4 mD), i.e. 10**-15.5 m2.
SAND_CUTOFF_MD = (10.0**-12 * 10.0**-19) ** 0.5 / MD_TO_M2

# The modes must be clearly separated around the cutoff (they are, by ~7
# orders of magnitude); anything tighter than this factor is ambiguous.
MIN_GAP_FACTOR = 10.0


def read_include_block(path: Path, keyword: str):
    """Values of the first `keyword` block in an ECLIPSE include file."""
    values = []
    in_block = False
    with open(path) as f:
        for line in f:
            tokens = line.split("--", 1)[0].split()
            if not tokens:
                continue
            if not in_block:
                if tokens[0].upper() == keyword.upper():
                    in_block = True
                continue
            if "/" in tokens:
                values.extend(float(t) for t in tokens[: tokens.index("/")])
                break
            values.extend(float(t) for t in tokens)

    if not in_block:
        raise ValueError(f"No {keyword} block in {path}")
    return np.asarray(values)


def make_geon_data(simulation_dir: Path, force: bool):
    perm_files = sorted(simulation_dir.glob("PERM_*.INC"))
    poro_files = sorted(simulation_dir.glob("PORO_*.INC"))
    if len(perm_files) != 1 or len(poro_files) != 1:
        raise ValueError(
            f"Expected exactly one PERM_*.INC and one PORO_*.INC in "
            f"{simulation_dir}, found {perm_files} and {poro_files}"
        )

    permx = read_include_block(perm_files[0], "PERMX")
    poro = read_include_block(poro_files[0], "PORO")

    for name, values, sentinel in (
        ("PERMX", permx, CO2_PERM_MD),
        ("PORO", poro, CO2_PORO),
    ):
        if len(values) < MODEL_CELLS:
            raise ValueError(
                f"{name} block in {perm_files[0] if name == 'PERMX' else poro_files[0]} "
                f"has {len(values)} values, fewer than the {MODEL_CELLS} "
                f"model cells (100x100x10)"
            )
        extra = values[MODEL_CELLS:]
        if len(extra) and not np.all(extra == sentinel):
            raise ValueError(
                f"The {len(extra)} values after the model cells in the "
                f"{name} block are not the CO2-layer sentinel "
                f"{sentinel}: unexpected include layout"
            )

    permx_model = permx[:MODEL_CELLS]
    poro_model = poro[:MODEL_CELLS]
    if np.any(permx_model <= 0):
        raise ValueError(
            "Non-positive PERMX in the model cells; cannot classify facies"
        )

    sand = permx_model > SAND_CUTOFF_MD
    silt = ~sand
    if sand.any() and silt.any():
        gap = permx_model[sand].min() / permx_model[silt].max()
        if gap < MIN_GAP_FACTOR:
            raise ValueError(
                f"The sand and silt PERMX modes are only a factor {gap:.3g} "
                f"apart around the cutoff {SAND_CUTOFF_MD:.3g} mD; refusing "
                f"to guess the facies map"
            )

    shape = (1, MODEL_NZ, MODEL_NY, MODEL_NX)
    facies = np.where(sand, 1.0, 2.0).reshape(shape)
    poro_arr = poro_model.reshape(shape[1:])
    perm_arr = np.log10(permx_model * MD_TO_M2).reshape(shape[1:])

    out_path = simulation_dir / "geon_data.npz"
    if out_path.exists():
        existing = np.load(out_path)
        if "seed" in existing.files and not force:
            raise ValueError(
                f"{out_path} carries a model-script seed; rerun with --force "
                f"to overwrite it"
            )

    np.savez(out_path, facies=facies, poro=poro_arr, perm=perm_arr)

    n_sand = int(sand.sum())
    n_silt = int(silt.sum())
    composition = (
        f"{n_sand} sand / {n_silt} silt cells"
        if n_silt
        else f"{n_sand} sand cells (single facies)"
    )
    print(f"Saved {out_path} ({composition})")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("simulation_dir", metavar="SIMULATION_DIR",
                        help="simulation folder with the PERM_*/PORO_*.INC files")
    parser.add_argument("--force", action="store_true",
                        help="overwrite a geon_data.npz that carries a model seed")
    args = parser.parse_args()

    simulation_dir = Path(args.simulation_dir)
    if not simulation_dir.is_dir():
        sys.exit(f"Simulation folder not found: {simulation_dir}")

    try:
        make_geon_data(simulation_dir, args.force)
    except ValueError as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
