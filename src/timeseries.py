"""SMD and UCR windows, reconstruction scores and VUS-AUROC."""

import numpy as np
import torch
from scipy.integrate import trapezoid
from sklearn.metrics import roc_auc_score
from torch.utils.data import TensorDataset

from .flow import reconstruct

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


def vus_roc(labels, scores, buffer=50, thresholds=250):
    """TSB-UAD VUS-ROC with soft range extensions and existence-weighted recall."""
    labels = np.asarray(labels, dtype=bool)
    if not labels.any() or labels.all():
        raise ValueError("VUS requires both normal and anomalous points")
    edges = np.flatnonzero(np.diff(np.r_[False, labels, False])).reshape(-1, 2)
    ordered = np.sort(-scores)
    cuts = ordered[np.linspace(0, len(scores) - 1, thresholds).astype(int)]
    predicted = ordered.searchsorted(cuts, side="right")
    # Bin each sample by the first threshold that detects it, grouping ties.
    first = cuts.searchsorted(-scores)
    hits = np.bincount(first[labels], minlength=thresholds).cumsum()
    areas = []
    for window in range(buffer + 1):
        extra = np.zeros(len(scores))
        ranges = []
        for left, right in edges:
            start = max(0, left - window // 2)
            stop = min(len(scores), right + window // 2)
            if window:
                extra[start:left] += np.sqrt(
                    1 - np.arange(left - start, 0, -1) / window
                )
                extra[right:stop] += np.sqrt(
                    1 - np.arange(1, stop - right + 1) / window
                )
            if ranges and ranges[-1][1] > start:
                ranges[-1][1] = stop
            else:
                ranges.append([start, stop])
        extra[labels] = 0
        bonus = np.bincount(
            first, weights=np.minimum(extra, 1), minlength=thresholds
        ).cumsum()
        detected = [first[a:b].min() for a, b in ranges]
        existence = np.bincount(detected, minlength=thresholds).cumsum() / len(ranges)
        positives = labels.sum() + 0.5 * bonus
        tp = hits + bonus
        tpr = np.minimum(tp / positives, 1) * existence
        fpr = (predicted - tp) / (len(labels) - positives)
        areas.append(trapezoid(np.r_[0, tpr, 1], np.r_[0, fpr, 1]))
    return float(np.mean(areas))


def smooth(scores, options):
    scores = scores.astype(np.float64).copy()
    scores[: options["zero_prefix"]] = 0
    w = options["smooth"]
    return np.convolve(scores, np.ones(w) / w, mode="same")


@torch.inference_mode()
def evaluate(model, root, cfg, names, device, steps, tau):
    options = cfg["eval"]
    gen = torch.Generator(device=device).manual_seed(options["seed"])
    # Sample in the original channel-first layout. All windows share this draw.
    noise = torch.randn(
        1,
        cfg["model"]["channels"],
        cfg["model"]["length"],
        device=device,
        generator=gen,
    ).transpose(1, 2)
    rows = []
    for name in names:
        data, ids, labels = windows(root, cfg, name, False)
        errors = []
        for x, y in zip(data.split(options["batch"]), ids.split(options["batch"])):
            x = x.to(device)
            pred = reconstruct(model, x, y.to(device), noise, tau, steps)
            errors.append((pred - x).square().sum(-1).cpu())
        scores = smooth(torch.cat(errors).numpy().ravel()[: len(labels)], options)
        rows.append(
            dict(
                entity=name,
                vus_roc=vus_roc(labels, scores, options["buffer"]),
                auroc=roc_auc_score(labels, scores),
            )
        )
    return rows
