"""Interface between the shared ODD loop and each dataset protocol."""

from typing import NamedTuple

import numpy as np
import torch

from ..models.tokens import TokenDiT
from ..utils.logging import write_csv


class Batch(NamedTuple):
    """The model consumes x and condition. Metadata stays with the scorer."""

    x: torch.Tensor
    condition: torch.Tensor | None = None
    metadata: object = None


class Modality:
    requires_checkpoint = True
    shared_noise = False
    token_kind = None
    classes = None

    def __init__(self, args, config, device, run, entities):
        self.args = args
        self.cfg = config
        self.device = device
        self.run = run
        self.entities = entities
        self.root = args.data_dir / config.get("root", "")
        self.options = config["eval"]
        self.batch_size = args.batch_size or self.options["batch_size"]

    @staticmethod
    def jobs(dataset, entities):
        """Each job has a checkpoint subdirectory and a list of entities."""
        return [("", [])]

    def build_model(self):
        return TokenDiT(self.token_kind, **self.cfg["model"])

    def build_dataset(self, split):
        """Training samples are (input, condition) pairs."""
        raise NotImplementedError

    def encode(self, x, condition):
        """Inputs are already features unless an online backbone is needed."""
        return x, condition

    def batches(self, data):
        """Stream test batches in the order required by compute_metrics."""
        raise NotImplementedError

    def noise_seed(self, steps):
        return self.args.noise_seed

    def sample_noise(self, x, generator):
        return torch.randn(x.shape, device=x.device, generator=generator)

    def anomaly_score(self, x, reconstructions, metadata):
        """Consume one or more reconstructions of the same input."""
        raise NotImplementedError

    def compute_metrics(self, data, predictions, folder):
        """Consume (metadata, scores) pairs and return one record per entity."""
        raise NotImplementedError

    def benchmark_batches(self):
        """Time-series and pose benchmarks use one resident window."""
        model = self.cfg["model"]
        x = torch.randn(1, model["length"], model["channels"], device=self.device)
        batch = Batch(x, torch.zeros(1, dtype=torch.long, device=self.device))
        while True:
            yield batch

    def reduce_scores(self, scores):
        return scores

    def report(self, output, results):
        summary = []
        for (solver, tau, steps), rows in results.items():
            metrics = {
                k: float(np.mean([r[k] for r in rows]))
                for k in rows[0]
                if k != "entity"
            }
            prefix = "" if solver == "euler" else solver + "_"
            write_csv(
                output / f"{prefix}tau{tau:g}_k{steps}.csv",
                rows + [dict(entity="average", **metrics)],
            )
            summary.append(
                dict(steps=steps, tau=tau, solver=solver, entities=len(rows), **metrics)
            )
            print(output, summary[-1], flush=True)
        write_csv(output / "summary.csv", summary)
