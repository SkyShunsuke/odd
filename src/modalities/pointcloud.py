"""Point-MAE preparation and group-to-point anomaly scoring."""

from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from ..datasets import pointcloud as clouds
from .base import Batch, Modality


class PointCloud(Modality):
    token_kind = "cloud"

    def __init__(self, args, config, device, run, entities):
        super().__init__(args, config, device, run, entities)
        self.cache = args.cache or args.data_dir / "mc3dad_cache" / config.get(
            "cache", args.dataset
        )
        self.weights = args.pointmae or args.data_dir / "pretrain_ckp/modelnet_8k.pth"

    def prepare(self):
        clouds.prepare(self.root, self.cfg, self.cache, self.weights, self.device)

    def build_dataset(self, split):
        if split == "train":
            return clouds.train_data(self.cache, self.cfg)
        groups = defaultdict(list)
        for record in clouds.records(self.cfg, "test"):
            groups[record["clsname"]].append(record)
        return groups

    def batches(self, data):
        mean, std = clouds.stats(self.cache, self.device)
        for records in data.values():
            for record in records:
                tokens, centers, nearest, mask = clouds.load(
                    self.cache, record, test=True
                )
                x = (tokens.to(self.device) - mean) / std
                yield Batch(
                    x[None],
                    centers[None],
                    (nearest.to(self.device), mask, record["label"]),
                )

    def noise_seed(self, steps):
        return self.args.noise_seed + steps

    def anomaly_score(self, x, reconstructions, metadata):
        """Average reconstructed tokens before projecting errors to original points."""
        prediction = sum(reconstructions) / self.options["draws"]
        error = (prediction - x).norm(dim=-1)
        nearest = metadata[0]
        kernel = self.options["smoothing"]
        return F.avg_pool1d(
            error[:, None, nearest], kernel, stride=1, padding=kernel // 2
        ).flatten()

    def compute_metrics(self, data, predictions, folder):
        rows = []
        for name, records in data.items():
            labels, objects, masks, scores = [], [], [], []
            for _ in records:
                (_, mask, label), points = next(predictions)
                labels.append(label)
                objects.append(points.max().item())
                masks.append(mask)
                scores.append(points.cpu().numpy())
            obj = roc_auc_score(labels, objects)
            pixel = roc_auc_score(np.concatenate(masks), np.concatenate(scores))
            rows.append(
                dict(
                    entity=name,
                    object_auroc=obj,
                    point_auroc=pixel,
                    mad=(obj + pixel) / 2,
                )
            )
        return rows

    def benchmark_batches(self):
        paths = [
            self.cache / "reg" / f"{clouds.key(r)}.npy"
            for r in clouds.records(self.cfg, "test")
        ]
        path = sorted(paths, key=lambda p: p.stat().st_size)[len(paths) // 2]
        points = torch.from_numpy(np.load(path)).to(self.device)
        backbone = clouds.extractor(self.cfg, self.weights, self.device)
        mean, std = clouds.stats(self.cache, self.device)
        while True:
            tokens, centers, nearest = clouds.extract(backbone, points)
            yield Batch(
                ((tokens - mean) / std)[None], centers[None], (nearest, None, None)
            )

    def reduce_scores(self, scores):
        return scores.max()
