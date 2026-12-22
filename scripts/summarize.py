"""Summarize complete one-step runs across training seeds in percentage points."""

import argparse
import csv
import statistics
from pathlib import Path

METRICS = (
    "img_auroc",
    "img_ap",
    "img_f1max",
    "px_auroc",
    "px_ap",
    "px_f1max",
    "px_aupro",
    "mad",
)


def summarize(root, seeds, noise_seed):
    if len(seeds) != len(set(seeds)):
        raise ValueError("Use distinct training seeds")
    rows = []
    for seed in seeds:
        path = root / f"seed{seed}" / f"odd_full_noise{noise_seed}" / "summary.csv"
        with path.open() as file:
            (row,) = csv.DictReader(file)
        if (
            row["solver"] != "euler"
            or int(row["steps"]) != 1
            or float(row["tau"]) != 0.9
        ):
            raise ValueError(f"Unexpected one-step protocol in {path}")
        rows.append({name: 100 * float(row[name]) for name in METRICS})
    with (root / "table1.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["metric", "runs", "mean", "std"])
        writer.writeheader()
        for name in METRICS:
            values = [row[name] for row in rows]
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else None
            writer.writerow(dict(metric=name, runs=len(values), mean=mean, std=std))
            suffix = f" ± {std:.2f}" if std is not None else ""
            print(f"{name:12} {mean:.2f}{suffix}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(6)))
    parser.add_argument("--noise-seed", type=int, default=0)
    args = parser.parse_args()
    summarize(args.root, args.seeds, args.noise_seed)
