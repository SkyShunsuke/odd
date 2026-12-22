"""FlowAD image scores and per-category metrics, with ADEval-style pixel curves."""

import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import label
from sklearn.metrics import average_precision_score, roc_auc_score

BINS = 1000


def image_scores(ranges, sums):
    """Normalize both statistics over the entire test split before grouping by class."""

    def scale(values):
        return (values - values.min()) / (np.ptp(values) + 1e-8)

    return scale(ranges) + scale(sums)


def f1_max(tp, fp):
    return float(np.max(2 * tp / (tp[-1] + tp + fp + 1e-8)))


def image_metrics(targets, scores):
    if not targets.any() or targets.all():
        raise ValueError("Image metrics require both normal and anomalous test images")
    bins = ((scores - scores.min()) / (np.ptp(scores) + 1e-8) * BINS).astype(int)
    pos = np.bincount(bins[targets], minlength=BINS + 1)
    neg = np.bincount(bins[~targets], minlength=BINS + 1)
    return {
        "img_auroc": float(roc_auc_score(targets, scores)),
        "img_ap": float(average_precision_score(targets, scores)),
        "img_f1max": f1_max(pos[::-1].cumsum(), neg[::-1].cumsum()),
    }


def pixel_ap(masks, scores, chunk=16_000_000):
    """Exact AP at distinct positive scores, counting tied predictions together."""
    thresholds, counts = np.unique(scores[masks], return_counts=True)
    tp = counts[::-1].cumsum()[::-1]
    predicted = np.zeros_like(tp)
    values = scores.ravel()
    for start in range(0, len(values), chunk):
        block = np.sort(values[start : start + chunk])
        predicted += len(block) - np.searchsorted(block, thresholds)
    return float(np.sum(counts * (tp / predicted)) / tp[0])


def pixel_metrics(masks, scores):
    """Accumulate 1,000-bin curves. Each 8-connected region contributes equally to PRO."""
    if not masks.any() or masks.all():
        raise ValueError("Pixel metrics require both positive and negative pixels")
    low, span = scores.min(), np.ptp(scores)
    pos = np.zeros(BINS + 1)
    neg = np.zeros_like(pos)
    region = np.zeros_like(pos)
    for mask, score in zip(masks, scores):
        bins = ((score - low) / (span + 1e-8) * BINS).astype(int)
        neg += np.bincount(bins[~mask], minlength=BINS + 1)
        if mask.any():
            components, _ = label(mask, structure=np.ones((3, 3)))
            ids = components[mask]
            weights = 1 / np.bincount(ids)[ids]
            pos += np.bincount(bins[mask], minlength=BINS + 1)
            region += np.bincount(bins[mask], weights=weights, minlength=BINS + 1)

    tp, fp = pos[::-1].cumsum(), neg[::-1].cumsum()
    # Start the curves at zero and include the threshold at FPR 0.3 by interpolation.
    fpr = np.r_[0, fp / fp[-1]]
    tpr = np.r_[0, tp / tp[-1]]
    pro = np.r_[0, region[::-1].cumsum() / region.sum()]
    keep = fpr <= 0.3
    area = trapezoid(np.r_[pro[keep], np.interp(0.3, fpr, pro)], np.r_[fpr[keep], 0.3])
    return {
        "px_auroc": float(trapezoid(tpr, fpr)),
        "px_ap": pixel_ap(masks, scores),
        "px_f1max": f1_max(tp, fp),
        "px_aupro": float(area / 0.3),
    }


def summarize(classes, records, pixels):
    """Combine shards, score each category, then macro-average across categories."""
    indices, targets, ranges, sums = map(
        np.concatenate, zip(*(records[c] for c in classes))
    )
    scores = image_scores(ranges, sums)
    results = {}
    offset = 0
    for name in classes:
        end = offset + len(records[name][0])
        metrics = image_metrics(targets[offset:end], scores[offset:end])
        metrics.update(pixels[name])
        metrics["mad"] = float(np.mean(list(metrics.values())))
        results[name] = metrics
        offset = end
    results["average"] = {
        key: float(np.mean([results[c][key] for c in classes]))
        for key in results[classes[0]]
    }
    return results, indices, scores
