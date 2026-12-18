"""Plotting library for the OPM Flow vs invasion percolation comparison runs.

Modules:
    constants         -- plotting-stage constants
    data              -- per-simulation loading, statistics, and the stats
                         JSON written/read by the plots stage
    simulation_plots  -- per-simulation figures (slice, 3d)
    batch_plots       -- batch-level plots, statistics, and their registry

Importing anything from this package first selects the non-interactive
Agg matplotlib backend (the workers run without a display).
"""

import matplotlib

matplotlib.use("Agg")
