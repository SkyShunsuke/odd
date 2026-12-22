"""One-step scoring, reconstruction sweeps and inference throughput."""

import itertools
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from .data import SIZE
from .flow import NFE, anomaly_maps, reconstruct
from .metrics import pixel_metrics, summarize
from .utils import rank, world_size, write_csv


def score_batch(backbone, model, images, labels, noise, precision, **settings):
    features = backbone(images)
    with torch.autocast(
        images.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"
    ):
        prediction = reconstruct(model, features, labels, noise, **settings)
    return anomaly_maps(features, prediction, SIZE)


def shared_noise(device, resolution, seed):
    """Use the same perturbation for all samples, ranks and sweep points."""
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(
        (1, 272, resolution, resolution), device=device, generator=generator
    )


def score_category(batches, count, score, pixel, save_dir):
    """Retain full-resolution maps for just one category at a time."""
    indices = np.empty(count, dtype=np.int64)
    labels = np.empty(count, dtype=bool)
    ranges = np.empty(count, dtype=np.float32)
    sums = np.empty_like(ranges)
    if pixel:
        scores = np.empty((count, SIZE, SIZE), dtype=np.float32)
        masks = np.empty_like(scores, dtype=bool)
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    offset = 0
    while offset < count:
        batch = next(batches)
        maps = score(batch).float().cpu().numpy()
        if not np.isfinite(maps).all():
            raise FloatingPointError("Non-finite anomaly scores")
        rows = slice(offset, offset + len(maps))
        indices[rows] = batch["index"].numpy()
        labels[rows] = batch["anomaly"].numpy()
        ranges[rows] = np.ptp(maps, axis=(1, 2))
        sums[rows] = maps.sum(axis=(1, 2))
        if pixel:
            scores[rows] = maps
            masks[rows] = batch["mask"].numpy()
        if save_dir:
            for idx, array in zip(indices[rows], maps):
                np.save(save_dir / f"{idx}.npy", array)
        offset += len(maps)
    metrics = pixel_metrics(masks, scores) if pixel else {}
    return (indices, labels, ranges, sums), metrics


@torch.no_grad()
def evaluate(model, backbone, dataset, args, options, device, output):
    model.eval()
    noise = shared_noise(device, backbone.resolution, args.noise_seed)
    batch_size = args.batch_size or options["batch_size"]
    # Assign complete classes to ranks without padding the test split.
    categories = list(zip(dataset.classes, dataset.ranges))[rank() :: world_size()]
    sampler = [
        group[i : i + batch_size]
        for _, group in categories
        for i in range(0, len(group), batch_size)
    ]
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    sweep = options["sweeps"][args.sweep]
    grid = itertools.product(
        args.solvers or sweep["solvers"],
        args.tau or sweep["tau"],
        args.steps or sweep["steps"],
    )
    summary = []
    for solver, tau, steps in grid:
        settings = dict(solver=solver, tau=tau, steps=steps)
        folder = output / f"{solver}_tau{tau:g}_k{steps}"

        def score(batch):
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["class"].to(device, non_blocking=True)
            return score_batch(
                backbone, model, images, labels, noise, args.precision, **settings
            )

        batches = iter(loader)
        records, pixels = {}, {}
        for name, group in categories:
            save_dir = folder / "maps" / name if args.save_maps else None
            records[name], pixels[name] = score_category(
                batches, len(group), score, dataset.pixel_metrics, save_dir
            )
        if world_size() > 1:
            shards = [None] * world_size()
            dist.all_gather_object(shards, (records, pixels))
            for shard, values in shards:
                records.update(shard)
                pixels.update(values)
        if rank() != 0:
            continue
        results, indices, scores = summarize(dataset.classes, records, pixels)
        write_csv(
            folder / "metrics.csv",
            ({"class": name, **values} for name, values in results.items()),
        )
        write_csv(
            folder / "scores.csv",
            (
                {
                    "index": i,
                    "image": dataset.samples[i].image.relative_to(args.data_dir),
                    "anomaly": int(dataset.samples[i].anomaly),
                    "score": s,
                }
                for i, s in zip(indices, scores)
            ),
        )
        row = dict(**settings, nfe=steps * NFE[solver], **results["average"])
        summary.append(row)
        one_step = {
            (r["solver"], r["tau"]): r["mad"] for r in summary if r["steps"] == 1
        }
        for point in summary:
            base = one_step.get((point["solver"], point["tau"]))
            point["delta_mad_pp"] = (
                100 * (point["mad"] - base) if base is not None else None
            )
        write_csv(output / "summary.csv", summary)
        print(f"{folder}  mAD {100 * row['mad']:.2f}%", flush=True)


@torch.inference_mode()
def benchmark(model, backbone, args, device, output):
    """Time resident inputs through feature extraction, reconstruction and score reduction."""
    model.eval()
    size = args.batch_size or 64
    images = torch.randn(size, 3, SIZE, SIZE, device=device)
    labels = torch.arange(size, device=device) % model.labels.num_embeddings
    noise = shared_noise(device, backbone.resolution, args.noise_seed)

    def run():
        maps = score_batch(backbone, model, images, labels, noise, args.precision)
        values = maps.flatten(1)
        ranges = values.amax(1) - values.amin(1)
        sums = values.sum(1)

        def scale(x):
            return (x - x.min()) / (x.max() - x.min() + 1e-8)

        return scale(ranges) + scale(sums)

    for _ in range(args.warmup):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.iterations):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    row = dict(
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        precision=args.precision,
        batch_size=size,
        iterations=args.iterations,
        fps=size * args.iterations / elapsed,
    )
    write_csv(output / "fps.csv", [row])
    print(row)
