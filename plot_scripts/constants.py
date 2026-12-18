"""Constants used by the plotting stage only.

The constants shared with other stages (NUM_LAYERS, TOP_LAYER_INDEX,
DECK_BASENAME, SIGMA, THETA) live in common.py. Note: the invasion
percolation stage deliberately uses slightly different values for the
millidarcy conversion and the J-function (see submit_invasion_percolation.py,
IP_MD_TO_M2 / IP_J_VAL); the discrepancies are preserved as-is.
"""

DEFAULT_TOLERANCE = 1e-2

# The IP runner writes "invasion_percolation_rewrite.out"; older runs wrote the
# "_MM_" variant. The first existing candidate is used.
IP_FILE_CANDIDATES = (
    "invasion_percolation_rewrite.out",
    "invasion_percolation_MM_rewrite.out",
)

MD_TO_M2 = 9.869233e-16  # millidarcy -> m2
BAR_TO_PA = 1e5

# Brooks-Corey style parameters used to invert the Leverett J-function into a
# gas saturation for the IP plume (per-simulation figures).
IP_PT = 0.100461402758422
IP_LAMBDA = 0.805312366713021

# Inversion parameters used by the per-simulation diagnostics
# (deliberately different from IP_PT/IP_LAMBDA above).
DIAG_PT = 0.0421750462735985
DIAG_LAMBDA = 1.32970114057964

LABEL_MAP = {
    "BATCH-stable_70_30": "Short λ 70/30",
    "BATCH-stable_90_10": "Short λ 90/10",
    "BATCH-layered_70_30": "Long λ 70/30",
    "BATCH-layered_90_10": "Long λ 90/10",
    "BATCH-100_sand": "100% Sand",
    "BATCH-sand_100": "100% Sand",
}

# Batches that should be moved last when plotting several cases side by side
# (config.yaml names the case "sand_100", older runs used "100_sand").
SAND_BATCH_BASENAMES = {"BATCH-100_sand", "BATCH-sand_100"}
