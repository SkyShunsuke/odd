"""Run the same reconstruction and scoring pipeline for evaluation and timing."""

import itertools
import time

import torch

from ..utils.distributed import rank
from .flow import reconstruct


def grid(args, options):
    """CLI values override individual axes of a named sweep."""
    sweep = options.get("sweeps", {}).get(args.sweep, {})
    points = itertools.product(
        args.solvers or sweep.get("solvers", ["euler"]),
        args.tau or sweep.get("tau", [options.get("tau", 0.9)]),
        args.steps or sweep.get("steps", [1]),
    )
    return list(dict.fromkeys(points))


class Scorer:
    """Keep one random stream per sweep point, sharing draws when requested."""

    def __init__(self, model, modality, solver, tau, steps):
        self.model = model
        self.modality = modality
        self.settings = dict(solver=solver, tau=tau, steps=steps)
        seed = modality.noise_seed(steps)
        self.generator = torch.Generator(device=modality.device).manual_seed(seed)
        self.noise = None

    def reconstructions(self, x, condition):
        for _ in range(self.modality.options.get("draws", 1)):
            if self.modality.shared_noise:
                if self.noise is None:
                    self.noise = self.modality.sample_noise(x[:1], self.generator)
                noise = self.noise
            else:
                noise = self.modality.sample_noise(x, self.generator)
            yield reconstruct(self.model, x, condition, noise, **self.settings)

    def __call__(self, batch):
        device = self.modality.device
        x = batch.x.to(device, non_blocking=True)
        condition = batch.condition
        if condition is not None:
            condition = condition.to(device, non_blocking=True)
        x, condition = self.modality.encode(x, condition)
        with torch.autocast(
            device.type,
            dtype=torch.bfloat16,
            enabled=self.modality.args.precision == "bf16",
        ):
            predictions = self.reconstructions(x, condition)
            return self.modality.anomaly_score(x, predictions, batch.metadata)


@torch.no_grad()
def evaluate(model, modality, data, output, results):
    """Stream scores into each modality's metrics without retaining the whole split."""
    model.eval()
    for solver, tau, steps in grid(modality.args, modality.options):
        folder = output / f"{solver}_tau{tau:g}_k{steps}"
        score = Scorer(model, modality, solver, tau, steps)
        predictions = (
            (batch.metadata, score(batch)) for batch in modality.batches(data)
        )
        rows = modality.compute_metrics(data, predictions, folder)
        if rank() == 0:
            results[solver, tau, steps].extend(rows)


@torch.inference_mode()
def benchmark(model, modality, results):
    """Include device-resident feature extraction and scoring in each timed batch."""
    model.eval()
    args, device = modality.args, modality.device
    for point in grid(args, modality.options):
        score = Scorer(model, modality, *point)
        batches = modality.benchmark_batches()
        # Initialize any frozen feature extractor before timing.
        first = next(batches)
        for _ in range(args.warmup):
            modality.reduce_scores(score(next(batches)))
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.iterations):
            modality.reduce_scores(score(next(batches)))
        if device.type == "cuda":
            torch.cuda.synchronize()
        fps = len(first.x) * args.iterations / (time.perf_counter() - start)
        results[point].append(
            dict(
                entity=modality.run.name if modality.run != args.run else args.dataset,
                fps=fps,
            )
        )
