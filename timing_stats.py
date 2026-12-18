"""Timing statistics from the stats_BATCH-*.json files of a run.

Usage:
    python3 timing_stats.py RUN_DIR

Parses every stats_BATCH-*.json in RUN_DIR and prints the flow vs invasion
percolation (IP) run-time statistics, pooled and per batch: mean/std/min/
median/max, the flow -> IP speedup (flow_time_s / ip_time_s per simulation),
per-batch totals, and the correlations of the run times with the breakthrough
step and the plume sizes. Simulations without timing data (older runs) are
counted and skipped.
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def load(run_dir):
    rows = []
    for path in glob.glob(os.path.join(run_dir, "stats_BATCH-*.json")):
        with open(path) as f:
            data = json.load(f)
        batch = data["batch"].replace("BATCH-", "")
        for sim in data["simulations"]:
            rows.append({
                "batch": batch,
                "sim": os.path.basename(sim["folder"]),
                "flow_s": sim.get("flow_time_s"),
                "ip_s": sim.get("ip_time_s"),
                "bt_step": sim.get("breakthrough_step"),
                "sgas_flow": sim.get("total_sgas_flow"),
                "sgas_ip": sim.get("total_sgas_ip"),
            })
    df = pd.DataFrame(rows)
    # Project case order: everything alphabetical, 100% sand last.
    batches = sorted(df["batch"].unique())
    order = [b for b in batches if "sand" not in b] + [b for b in batches if "sand" in b]
    df["batch"] = pd.Categorical(df["batch"], categories=order)
    df["speedup"] = df["flow_s"] / df["ip_s"]
    return df.sort_values(["batch", "sim"]).reset_index(drop=True)


def timing_row(df, label):
    def stats(col):
        s = df[col].dropna()
        return {
            "n": len(s),
            "mean": s.mean(), "std": s.std(),
            "min": s.min(), "median": s.median(), "max": s.max(),
            "total [min]": s.sum() / 60.0,
        }
    flow, ip, sp = stats("flow_s"), stats("ip_s"), stats("speedup")
    return {
        "case": label,
        "n": flow["n"],
        "flow mean": flow["mean"], "flow std": flow["std"],
        "flow min": flow["min"], "flow median": flow["median"], "flow max": flow["max"],
        "flow total [min]": flow["total [min]"],
        "ip mean": ip["mean"], "ip std": ip["std"],
        "ip min": ip["min"], "ip median": ip["median"], "ip max": ip["max"],
        "ip total [min]": ip["total [min]"],
        "speedup mean": sp["mean"], "speedup median": sp["median"],
        "speedup min": sp["min"], "speedup max": sp["max"],
    }


def print_table(rows):
    df = pd.DataFrame(rows).set_index("case")
    with pd.option_context("display.float_format", "{:8.1f}".format):
        print(df.to_string())


def print_correlations(df):
    d = df.dropna(subset=["flow_s", "ip_s"])
    print("\n=== correlations (Pearson, pooled over all timed simulations) ===")
    pairs = [
        ("flow time vs breakthrough step", d["flow_s"], d["bt_step"]),
        ("flow time vs flow plume size (total_sgas_flow)", d["flow_s"], d["sgas_flow"]),
        ("ip time vs ip plume size (total_sgas_ip)", d["ip_s"], d["sgas_ip"]),
        ("ip time vs flow time", d["ip_s"], d["flow_s"]),
    ]
    for label, a, b in pairs:
        valid = a.notna() & b.notna()
        if valid.sum() > 1:
            r = float(np.corrcoef(a[valid], b[valid])[0, 1])
            print(f"  {label:50s} r = {r:+.3f}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("run_dir", metavar="RUN_DIR",
                        help="directory containing stats_BATCH-*.json")
    parser.add_argument("--csv", metavar="PATH", default=None,
                        help="CSV output path (default: RUN_DIR/timing_stats.csv)")
    args = parser.parse_args()

    df = load(args.run_dir)

    n_missing = int(df["flow_s"].isna().sum() + df["ip_s"].isna().sum())
    if n_missing:
        print(f"note: {n_missing} timing values missing (older runs) -- skipped in the statistics\n")

    print("=== flow vs IP run times per batch (seconds) ===")
    rows = [timing_row(g, str(g["batch"].iloc[0])) for _, g in df.groupby("batch", observed=True)]
    rows.append(timing_row(df, "ALL"))
    print_table(rows)

    csv_path = args.csv or os.path.join(args.run_dir, "timing_stats.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"\nSaved summary table: {csv_path}")

    print_correlations(df)

    print("\n=== totals over the run (core-time; array tasks run in parallel) ===")
    timed = df.dropna(subset=["flow_s", "ip_s"])
    print(f"  flow: {timed['flow_s'].sum()/3600:.2f} core-hours | "
          f"ip: {timed['ip_s'].sum()/3600:.2f} core-hours | "
          f"speedup (total flow / total ip): {timed['flow_s'].sum()/timed['ip_s'].sum():.1f}x")
    slowest = timed.loc[timed["flow_s"].idxmax()]
    print(f"  slowest flow: {slowest['batch']}/{slowest['sim']} "
          f"({slowest['flow_s']:.0f} s, breakthrough step {slowest['bt_step']})")
    fastest = timed.loc[timed["flow_s"].idxmin()]
    print(f"  fastest flow: {fastest['batch']}/{fastest['sim']} "
          f"({fastest['flow_s']:.0f} s, breakthrough step {fastest['bt_step']})")


if __name__ == "__main__":
    main()
