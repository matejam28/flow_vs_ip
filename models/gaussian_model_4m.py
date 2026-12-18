"""Gaussian geological model (4 m cells) for one experiment.

Usage (as run by the flow jobs; submit_runs.py copies this script into the
batch directory as model.py):
    python3 model.py <experiment> <nthreads> <outdir>

    <experiment> selects the case parameters (see MODELS below):
    layered_70_30, layered_90_10, stable_70_30, stable_90_10, sand_100.

    The geostatistical seed is drawn in place with Python's random (stored in
    geon_data.npz); PORO_4m.INC, PERM_4m.INC and geon_data.npz are written
    into <outdir>.
"""

import os
import random
import sys

import geone as gn
import numpy as np

# -------------------------------------------------
# PER-EXPERIMENT PARAMETERS
# -------------------------------------------------
# r1: range (in metres) of the sand covariance model -- the correlation
#     length ("lambda") that distinguishes the layered (long) and stable
#     (short) cases
# p:  facies proportions (sandstone, siltstone); a single entry means a
#     single-facies (100% sand) model with no siltstone K2/P2 field
MODELS = {
    "layered_70_30": {"r1": [8, 8, 0.8], "p": [0.7, 0.3]},  # Long λ 70/30
    "layered_90_10": {"r1": [8, 8, 0.8], "p": [0.9, 0.1]},  # Long λ 90/10
    "stable_70_30": {"r1": [1, 1, 0.1], "p": [0.7, 0.3]},  # Short λ 70/30
    "stable_90_10": {"r1": [1, 1, 0.1], "p": [0.9, 0.1]},  # Short λ 90/10
    "sand_100": {"r1": [1, 0.1, 0.1], "p": [1.0]},  # 100% sand
}

argc = len(sys.argv)
nthreads = 8
outdir = ""
if argc == 4:
    experiment = sys.argv[1]
    nthreads = int(sys.argv[2])
    outdir = sys.argv[3]
    if experiment not in MODELS:
        print(
            f"Unknown experiment '{experiment}'. "
            f"Valid names: {', '.join(sorted(MODELS))}"
        )
        exit(1)
else:
    print(f"Run as: {sys.argv[0]} experiment nthreads outdir")
    exit(1)

params = MODELS[experiment]
two_facies = len(params["p"]) == 2

# Seed for the geostatistical realizations, drawn in place with Python's
# random and stored in geon_data.npz. Range: geone's C 'seed' field is a
# signed 32-bit int (values above 2**31-1 are rejected) and geone adds up
# to 986 to the seed internally, hence the headroom.
seed = random.randrange(2**31 - 1000)
print(f"Model: {experiment} (seed {seed})")

# 'Creation of variograms for each facies'
cov_model1 = gn.covModel.CovModel3D(
    elem=[
        # elementary contribution in METRES (we use exponential, but the distribution is still gaussian!)
        ("exponential", {"w": 0.5, "r": params["r1"]}),
        ("nugget", {"w": 0.0}),  # elementary contribution
    ],
    alpha=0,
    beta=0,
    gamma=0,
    name="model-2D example",
)  # orientation, dip, "moves the dip"

cov_model2 = gn.covModel.CovModel3D(
    elem=[
        # elementary contribution in METRES
        ("exponential", {"w": 0.6, "r": [1, 1, 0.1]}),
        ("nugget", {"w": 0.0}),  # elementary contribution
    ],
    alpha=0,
    beta=0,
    gamma=0,
    name="model-2D example",
)

cov_model = [cov_model1, cov_model2] if two_facies else [cov_model1]

# 'Geone grid to generate facies'
nx, ny, nz = 100, 100, 10  # number of cells
sx, sy, sz = 0.1, 0.1, 0.1  # cell unit
ox, oy, oz = 0.0, 0.0, 0.0  # origin

# New CO2-saturated layer settings
co2_layer_thickness = 300  # Total thickness in cm
co2_cell_thickness = 100  # Each cell in new layer is 1m thick
co2_layer = co2_layer_thickness // co2_cell_thickness  # 300m / 100m = 3 layers

dimension = [nx, ny, nz]
spacing = [sx, sy, sz]
origin = [ox, oy, oz]

# 'Facies generation'
category_values = list(range(1, len(params["p"]) + 1))
p = params["p"]  # probability (sandstone, siltstone)

facies = gn.geosclassicinterface.simulateIndicator3D(
    category_values,
    cov_model,
    dimension,
    spacing,
    origin,
    method="simple_kriging",
    searchRadiusRelative=1.0,
    nneighborMax=12,
    nreal=1,
    nthreads=nthreads,
    probability=p,
    seed=seed,
    verbose=1,
)

# 'Get facies distribution'
facies_image = facies["image"]
facies_val = facies_image.val[0, :, :, :]
# 'Create a mask for K-field generation'
mask_1 = facies_val == category_values[0]  # facies 1
mask_2 = facies_val == category_values[1] if two_facies else None  # facies 2


# 'K-field generation'
# K1: boundaries (from variance) - SANDSTONE
mean_K1 = -12
variance_1 = 0.041716343

K1_geone = gn.geosclassicinterface.simulate3D(
    cov_model1,
    dimension,
    spacing,
    origin,
    method="simple_kriging",
    searchRadiusRelative=1.0,
    nneighborMax=12,
    nreal=1,
    mask=mask_1,
    mean=mean_K1,
    var=variance_1,
    nthreads=nthreads,
    seed=seed,
    verbose=1,
)
K1 = K1_geone["image"].val[0, :, :, :]
K1[np.isnan(K1)] = 0

if two_facies:
    # K2: boundaries (from variance) - SHALE
    mean_K2 = -19
    variance_2 = 0.010990962

    K2_geone = gn.geosclassicinterface.simulate3D(
        cov_model2,
        dimension,
        spacing,
        origin,
        method="simple_kriging",
        searchRadiusRelative=1.0,
        nneighborMax=12,
        nreal=1,
        mask=mask_2,
        mean=mean_K2,
        var=variance_2,
        nthreads=nthreads,
        seed=seed,
        verbose=1,
    )
    K2 = K2_geone["image"].val[0, :, :, :]
    K2[np.isnan(K2)] = 0
    # K1 --> facies1 and K2 --> facies2; K merges both (like two pieces of a puzzle :))
    K = K1 + K2
else:
    K = K1.copy()


def zero_outside_unit_interval(arr):
    """Find inconsistent porosity values and put 0 where they occur."""
    for condition in (arr >= 1, arr < 0):
        for z, y, x in np.asarray(np.where(condition)).T.tolist():
            arr[z, y, x] = 0


P1 = K1.copy()
P1 = (P1 + 13.163) / 4.7811
zero_outside_unit_interval(P1)

if two_facies:
    P2 = K2.copy()
    P2 = (P2 + 19.435) / 4.2591
    zero_outside_unit_interval(P2)
    P = P1 + P2
else:
    P = P1.copy()

# Create a PORO.INC pFlotran file
with open(os.path.join(outdir, "PORO_4m.INC"), "w") as f:
    print("PORO", file=f)

    # Write original porosity values
    for poro in P.ravel():
        print(f"\t{poro}", file=f)

    # Write CO2 layer porosity (0.5)
    for _ in range(nx * ny * co2_layer):
        print("\t0.5", file=f)

    print("/", file=f)

# Create PERM.INC file
with open(os.path.join(outdir, "PERM_4m.INC"), "w") as f:
    print("PERMX", file=f)

    # Write original permeability values
    for perm in K.ravel():
        # converting from m2 to milidarcy (md) and making it non-logarithmic
        print(f"\t{10**perm / 9.869233e-16}", file=f)

    # Write CO2 layer permeability (10000 md)
    for _ in range(nx * ny * co2_layer):
        print("\t10000", file=f)

    print("/\n", file=f)

    print("PERMY", file=f)
    for perm in K.ravel():
        print(f"\t{10**perm / 9.869233e-16}", file=f)

    for _ in range(nx * ny * co2_layer):
        print("\t10000", file=f)

    print("/\n", file=f)

    print("PERMZ", file=f)
    for perm in K.ravel():
        print(f"\t{0.6 * 10**perm / 9.869233e-16}", file=f)

    for _ in range(nx * ny * co2_layer):
        print("\t10000", file=f)

    print("/", file=f)

np.savez(
    os.path.join(outdir, "geon_data.npz"),
    seed=seed,
    nthreads=nthreads,
    facies=facies["image"].val,
    poro=P,
    perm=K,
)
