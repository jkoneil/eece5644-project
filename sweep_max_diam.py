"""Sensitivity check for Experiment 2: rerun the analysis at several MAX_DIAM values.

Uses the CNN's existing run-wise predictions (no retraining). For each MAX_DIAM it reruns
experiment2.analyze("run"), saves that run's per-cluster table to
results_exp2_v2/run/sweep/bins_<d>.csv, and prints one summary row per value.

NOTE: analyze() overwrites results_exp2_v2/run/{bins.csv, clusters.csv, exp2_summary.json} on
every pass. The last value in MAX_DIAMS is what stays on disk, so keep the value you report last.
If the script stops partway, rerun it (or rerun `python3 experiment2.py --stage analyze --split run`).

Written with help of Claude.
"""
from pathlib import Path

import pandas as pd

import experiment2 as e

MAX_DIAMS = [0.03, 0.05, 0.07, 0.10]   # end on the value you want left on disk


def main():
    total = len(e.load_windows(e.OUT_DIR / "run"))
    sweep = e.OUT_DIR_V2 / "run" / "sweep"
    sweep.mkdir(exist_ok=True)

    rows = []
    for d in MAX_DIAMS:
        e.MAX_DIAM = d                                     # recorded in exp2_summary.json
        e.cluster_styles.__defaults__ = (d, e.MIN_CLUSTER)  # defaults are fixed at def time
        s = e.analyze("run")

        b = pd.read_csv(e.OUT_DIR_V2 / "run" / "bins.csv")
        b.to_csv(sweep / f"bins_{d:.2f}.csv", index=False)
        b = b[b.mixed]
        bal = b.bin_balanced_acc_pooled_over_folds
        chance = 1 / b.n_valid_terrains
        rows.append(dict(
            max_diam=d,
            n_mixed=len(b),
            coverage=s["n_windows_used"] / total,           # share of all held-out windows tested
            bal_min=bal.min(),
            bal_mean=bal.mean(),
            near_chance=int((bal < chance + e.TOLERANCE).sum()),   # clusters where the CNN is near chance
            margin_plain=((b.acc_cnn - b.acc_majority) * b.n_windows_used).sum() / b.n_windows_used.sum(),
            gap=s["gap_mean"],
        ))

    table = pd.DataFrame(rows)
    table.to_csv(sweep / "summary.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
