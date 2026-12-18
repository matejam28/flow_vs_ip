"""Derive the 3m include files (PORO_3m.INC / PERM_3m.INC) from the 4m ones.

The 3m deck runs the same geological realization on a 12-layer grid --
two CO2 layers instead of the 4m deck's three. The thin-layer section
(layers 0-9, the 100 x 100 x 10 stack common to every deck) is identical
to the 4m includes, and the CO2-layer section below it is the same
constants (porosity 0.5, permeability 10000 mD) appended for two layers
instead of three. This is exactly how discussion_plots/PORO_3m.INC and
PERM_3m.INC relate to their 4m counterparts (this script reproduces them
byte-for-byte), so one freshly generated realization can serve all four
physics variants of a group.

Usage (as run by the batch groups' model job, right after
models/gaussian_model_4m.py has written the 4m includes and geon_data.npz
into <dir>):
    python3 make_3m_incs.py <dir>

Writes PORO_3m.INC and PERM_3m.INC into <dir>.
"""

import sys
from pathlib import Path

# Grid constants shared with models/gaussian_model_4m.py: the thin-layer
# stack is 100 x 100 x 10 cells; the CO2 section below it is 3 layers
# (4m deck, 13 layers total) resp. 2 layers (3m deck, 12 layers total).
CELLS_PER_LAYER = 10000
THIN_LAYERS = 10
CO2_LAYERS_4M = 3
CO2_LAYERS_3M = 2
THIN_VALUES = CELLS_PER_LAYER * THIN_LAYERS      # 100000
CO2_VALUES_4M = CELLS_PER_LAYER * CO2_LAYERS_4M  # 30000
CO2_VALUES_3M = CELLS_PER_LAYER * CO2_LAYERS_3M  # 20000

# The CO2-layer constants models/gaussian_model_4m.py writes.
PORO_CO2 = "\t0.5"
PERM_CO2 = "\t10000"

KEYWORDS = ("PORO", "PERMX", "PERMY", "PERMZ")


def read_sections(path: Path):
    """Split an include file into {keyword: [value lines]} sections.

    The files are a sequence of keyword lines (PORO, or PERMX/PERMY/
    PERMZ), each followed by one value per line and closed by a lone '/'.
    """
    sections = {}
    keyword = None
    values = []
    for line in path.read_text().splitlines():
        if line in KEYWORDS:
            keyword = line
            values = []
        elif line == "/":
            if keyword is not None:
                sections[keyword] = values
            keyword = None
        elif keyword is not None:
            values.append(line)
    return sections


def thin_values(values, co2_constant, what):
    """The thin-layer section of one keyword's values; validates that the
    remaining cells are the expected CO2-layer constant."""
    if len(values) != THIN_VALUES + CO2_VALUES_4M:
        sys.exit(f"ERROR: unexpected value count in {what} "
                 f"({len(values)}, expected {THIN_VALUES + CO2_VALUES_4M}); "
                 "is this a 4m include file?")
    co2 = values[THIN_VALUES:]
    if any(v != co2_constant for v in co2):
        sys.exit(f"ERROR: the CO2-layer section of {what} is not the "
                 f"constant {co2_constant!r}; refusing to derive the 3m "
                 "includes from it")
    return values[:THIN_VALUES]


def main():
    if len(sys.argv) != 2:
        sys.exit(f"Run as: {sys.argv[0]} <dir>  (containing PORO_4m.INC/PERM_4m.INC)")
    folder = Path(sys.argv[1])

    poro_path = folder / "PORO_4m.INC"
    perm_path = folder / "PERM_4m.INC"
    for path in (poro_path, perm_path):
        if not path.is_file():
            sys.exit(f"ERROR: {path} not found")

    poro = read_sections(poro_path)
    perm = read_sections(perm_path)
    for sections, source in ((poro, poro_path), (perm, perm_path)):
        missing = [k for k in (("PORO",) if sections is poro else ("PERMX", "PERMY", "PERMZ"))
                   if k not in sections]
        if missing:
            sys.exit(f"ERROR: {source} lacks the section(s) {', '.join(missing)}")

    thin_poro = thin_values(poro["PORO"], PORO_CO2, f"{poro_path} PORO")
    thin_perm = {k: thin_values(perm[k], PERM_CO2, f"{perm_path} {k}")
                 for k in ("PERMX", "PERMY", "PERMZ")}

    # The discussion-set 3m includes end without a trailing newline after
    # the final '/'; write the same bytes.
    with open(folder / "PORO_3m.INC", "w") as f:
        f.write("PORO\n")
        f.writelines(v + "\n" for v in thin_poro)
        f.write((PORO_CO2 + "\n") * CO2_VALUES_3M)
        f.write("/")

    with open(folder / "PERM_3m.INC", "w") as f:
        for i, keyword in enumerate(("PERMX", "PERMY", "PERMZ")):
            f.write(keyword + "\n")
            f.writelines(v + "\n" for v in thin_perm[keyword])
            f.write((PERM_CO2 + "\n") * CO2_VALUES_3M)
            f.write("/")
            if i < 2:
                f.write("\n\n")

    print(f"Wrote {folder / 'PORO_3m.INC'} and {folder / 'PERM_3m.INC'} "
          f"({THIN_VALUES} thin values + {CO2_VALUES_3M} CO2-layer values each)")


if __name__ == "__main__":
    main()
