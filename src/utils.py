"""Distributed setup and portable experiment files."""

import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def setup(device_type, seed, precision):
    device = torch.device(device_type)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
        torch.backends.cudnn.allow_tf32 = precision == "tf32"
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return device


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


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


def save_checkpoint(path, **state):
    """Replace a checkpoint only once the new file has been fully written."""
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def read_checkpoint(path, classes, architecture):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("classes", classes) != classes:
        raise ValueError("Checkpoint class order differs from the requested dataset")
    if checkpoint.get("architecture", architecture) != architecture:
        raise ValueError("Checkpoint architecture differs from the requested model")
    return checkpoint
