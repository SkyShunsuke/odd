"""Skeleton scoring over transforms, tracked people and overlapping windows."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from ..datasets.video import Trajectories
from .base import Batch, Modality


def frame_scores(cfg, data, losses):
    """Pool overlapping windows per person, then shift and smooth each clip."""
    options = cfg["eval"]
    targets, scores = [], []
    for key, (gt, mask) in data.clips.items():
        people = []
        for section, frames in data.persons.get(key, {}).values():
            if frames.min() < 0 or frames.max() >= len(gt):
                raise ValueError(f"Expected one-based frame IDs for {key}")
            person = np.zeros(len(gt), np.float32)
            np.maximum.at(person, frames, losses[section, None])
            people.append(person)
        score = np.zeros(len(gt), np.float32)
        if people:
            score = np.mean(people, axis=0) + np.ptp(np.log1p(people), axis=0)
        if mask is not None:
            score, gt = score[mask], gt[mask]
        shift = options["shift"]
        shifted = np.pad(score, (shift, 0))[: len(score)]
        scores.append(
            gaussian_filter1d(shifted, options["sigma"])
            if options["sigma"]
            else shifted
        )
        targets.append(gt)
    return targets, np.concatenate(scores)


class Video(Modality):
    token_kind = "pose"

    def build_dataset(self, split):
        run = self.args.checkpoint.parent if self.args.checkpoint else self.run
        return Trajectories(self.root, self.cfg, split == "train", run)

    def batches(self, data):
        for matrix in data.transforms:
            for x in data.x.split(self.batch_size):
                yield Batch(x @ matrix)

    def sample_noise(self, x, generator):
        return torch.randn(
            len(x), 2, x.shape[1], device=x.device, generator=generator
        ).transpose(1, 2)

    def anomaly_score(self, x, reconstructions, metadata):
        """Aggregate smooth-L1 errors after scoring each draw separately."""
        errors = torch.stack(
            [
                F.smooth_l1_loss(pred, x, reduction="none").mean((1, 2))
                for pred in reconstructions
            ]
        )
        return {"mean": errors.mean(0), "best": errors.amin(0)}

    def reduce_scores(self, scores):
        return scores[self.options["aggregation"]]

    def compute_metrics(self, data, predictions, folder):
        options = self.options
        scores_by_transform = {"mean": [], "best": []}
        for _ in data.transforms:
            losses = {"mean": [], "best": []}
            for _ in range(0, len(data.x), self.batch_size):
                _, scores = next(predictions)
                for agg, error in scores.items():
                    losses[agg].append(error.float().cpu().numpy())
            for agg, values in losses.items():
                labels, scores = frame_scores(self.cfg, data, np.concatenate(values))
                scores_by_transform[agg].append(scores)
        gt = np.concatenate(labels)
        bounds = np.cumsum([len(clip) for clip in labels])[:-1]
        metrics = {}
        for agg, transforms in scores_by_transform.items():
            average = np.mean(transforms, axis=0)
            metrics[agg + "_auroc"] = roc_auc_score(gt, average)
            clips = [
                roc_auc_score(y, score)
                for y, score in zip(labels, np.split(average, bounds))
                if 0 < y.sum() < len(y)
            ]
            metrics[agg + "_macro"] = np.mean(clips) if clips else float("nan")
        agg = options["aggregation"]
        return [
            dict(
                entity="all_clips",
                frame_auroc=metrics[agg + "_auroc"],
                macro_auroc=metrics[agg + "_macro"],
                **metrics,
            )
        ]
