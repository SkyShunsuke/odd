"""SMD machine conditioning and per-series UCR evaluation."""

import torch
from sklearn.metrics import roc_auc_score

from ..datasets.timeseries import MACHINES, train_data, windows
from ..metrics.timeseries import smooth, vus_roc
from .base import Batch, Modality


class TimeSeries(Modality):
    token_kind = "series"
    shared_noise = True

    @staticmethod
    def jobs(dataset, entities):
        available = (
            MACHINES if dataset == "smd" else [f"{i:03d}" for i in range(1, 251)]
        )
        names = entities or available
        if len(set(names)) != len(names) or set(names) - set(available):
            raise ValueError(
                f"Expected unique {dataset} entities from {available[0]} to {available[-1]}"
            )
        return [("", names)] if dataset == "smd" else [(name, [name]) for name in names]

    def build_dataset(self, split):
        if split == "train":
            return train_data(self.root, self.cfg, self.entities)
        return self.entities

    def batches(self, data):
        for name in data:
            x, ids, labels = windows(self.root, self.cfg, name, False)
            for start in range(0, len(x), self.batch_size):
                end = start + self.batch_size
                yield Batch(x[start:end], ids[start:end], (name, labels, end >= len(x)))

    def sample_noise(self, x, generator):
        # The archived implementation sampled in channel-first order.
        noise = torch.randn(
            x.transpose(1, 2).shape, device=x.device, generator=generator
        )
        return noise.transpose(1, 2)

    def anomaly_score(self, x, reconstructions, metadata):
        return (next(reconstructions) - x).square().sum(-1)

    def compute_metrics(self, data, predictions, folder):
        rows, errors = [], []
        for (name, labels, last), scores in predictions:
            errors.append(scores.cpu())
            if last:
                values = torch.cat(errors).numpy().ravel()[: len(labels)]
                values = smooth(values, self.options)
                rows.append(
                    dict(
                        entity=name,
                        vus_roc=vus_roc(labels, values, self.options["buffer"]),
                        auroc=roc_auc_score(labels, values),
                    )
                )
                errors.clear()
        return rows
