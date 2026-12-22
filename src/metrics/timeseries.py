"""Time-series score smoothing and VUS-AUROC."""

import numpy as np
from scipy.integrate import trapezoid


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
