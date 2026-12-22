"""SMD and UCR windows and split conventions."""

import numpy as np
import torch
from torch.utils.data import TensorDataset

MACHINES = [
    f"machine-{group}-{i}"
    for group, n in [(1, 8), (2, 9), (3, 11)]
    for i in range(1, n + 1)
]


def load_series(root, name, training):
    """Follow the archived AnomalyFilter split, including its UCR offset and leading zero."""
    if name in MACHINES:
        split = "train" if training else "test"
        values = np.loadtxt(root / split / f"{name}.txt", delimiter=",", ndmin=2)
        labels = (
            None
            if training
            else np.loadtxt(root / "test_label" / f"{name}.txt", delimiter=",").reshape(
                -1
            )
        )
        end = len(values)
    else:
        files = list(root.glob(f"{name}_*.txt"))
        if len(files) != 1:
            raise ValueError(f"Expected exactly one file for UCR {name} under {root}")
        path = files[0]
        end, start, stop = map(int, path.stem.split("_")[-3:])
        values = np.fromstring(path.read_text(), sep=" ")
        train = values[:end]
        values = (values - train.min()) / (np.ptp(train) or 1.0)
        labels = None
        if training:
            values = values[:end]
        else:
            values = values[end + 1 :]
            labels = np.zeros(len(values), dtype=int)
            labels[start - end : max(start + 1, stop) - end] = 1
            labels = np.r_[0, labels]
        values = np.r_[0.0, values][:, None]
    if training:
        values = values[: int(0.9 * len(values))]
    elif len(values) != len(labels):
        raise ValueError(f"Label length differs from series {name}")
    return torch.from_numpy(values.astype(np.float32)) * 2 - 1, labels, end


def windows(root, cfg, name, training):
    values, labels, end = load_series(root, name, training)
    length = cfg["model"]["length"]
    stride = cfg["stride"] if training else length
    if stride == "auto":
        stride = 1 if end < 10000 else (10 if end < 100000 else 100)
    if not training and name not in MACHINES:
        # Drop the incomplete UCR test window and its labels.
        values = values[: len(values) // length * length]
        labels = labels[: len(values)]
    if len(values) < length:
        raise ValueError(f"{name} is shorter than the window length")
    starts = torch.arange(0, len(values) - length + 1, stride)
    if starts[-1] + length < len(values):
        if stride == length:
            starts = torch.cat([starts, starts[-1:] + length])
        elif name in MACHINES:
            starts = torch.cat([starts, torch.tensor([len(values) - length])])
    indices = (starts[:, None] + torch.arange(length)).clamp_max(len(values) - 1)
    ids = torch.full((len(starts),), MACHINES.index(name) if name in MACHINES else 0)
    return values[indices], ids, labels


def train_data(root, cfg, names):
    data = [windows(root, cfg, name, True) for name in names]
    return TensorDataset(
        torch.cat([x for x, _, _ in data]), torch.cat([ids for _, ids, _ in data])
    )
