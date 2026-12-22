"""Write experiment settings and tabular results."""

import csv
from pathlib import Path

import torch
import yaml

from .distributed import world_size


def write_settings(path, args, config):
    info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    info.update(world_size=world_size(), torch_version=str(torch.__version__))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump({"arguments": info, "config": config}, sort_keys=False)
    )


def write_csv(path, rows, append=False):
    rows = iter(rows)
    first = next(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=first.keys())
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
