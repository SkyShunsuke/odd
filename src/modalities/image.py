"""Image feature extraction, class-wise streaming metrics and map export."""

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..core.flow import NFE
from ..datasets.image import CLASSES, MEAN, SIZE, STD, ImageDataset
from ..metrics.image import pixel_metrics, summarize
from ..models.dit import DiT
from ..models.efficientnet import EfficientNetB4
from ..models.optimal import PatchVelocity
from ..models.vae import load_vae
from ..utils.distributed import rank, world_size
from ..utils.logging import write_csv
from .base import Batch, Modality


class Image(Modality):
    shared_noise = True

    def __init__(self, args, config, device, run, entities):
        super().__init__(args, config, device, run, entities)
        self.classes = [args.category] if args.category else CLASSES[args.dataset]
        self.requires_checkpoint = args.model != "optimal"

    def build_model(self):
        architecture = self.cfg["model"]
        if self.args.model == "dit_s_vae":
            self.backbone = load_vae(
                self.args.data_dir / "pretrain_ckp", self.args.backbone_weights
            ).to(self.device)
            self.mean = MEAN.to(self.device)
            self.std = STD.to(self.device)
            return DiT(len(self.classes), **architecture)
        self.backbone = EfficientNetB4(
            architecture["resolution"], self.args.backbone_weights
        ).to(self.device)
        if self.args.model == "optimal":
            return PatchVelocity.from_dataset(
                self.backbone,
                self.build_dataset("train"),
                self.device,
                self.args.workers,
                self.batch_size,
            )
        return DiT(len(self.classes), **architecture)

    def build_dataset(self, split):
        args = self.args
        dataset = ImageDataset(
            args.dataset,
            args.data_dir,
            split,
            args.category,
            args.meta_dir,
            args.image_only,
        )
        if split == "test":
            # Each rank receives whole classes without padding the evaluation set.
            self.categories = list(zip(dataset.classes, dataset.ranges))[
                rank() :: world_size()
            ]
            sampler = [
                group[i : i + self.batch_size]
                for _, group in self.categories
                for i in range(0, len(group), self.batch_size)
            ]
            self.loader = DataLoader(
                dataset,
                batch_sampler=sampler,
                num_workers=args.workers,
                pin_memory=self.device.type == "cuda",
                persistent_workers=args.workers > 0,
            )
        return dataset

    def encode(self, x, condition):
        if self.args.model == "dit_s_vae":
            return self.backbone.encode(x * self.std + self.mean), condition
        return self.backbone(x), condition

    def batches(self, data):
        for item in self.loader:
            yield Batch(item["image"], item["class"], item)

    def anomaly_score(self, x, reconstructions, metadata):
        error = (next(reconstructions) - x).square().sum(1, keepdim=True)
        return F.interpolate(error, SIZE, mode="bilinear", align_corners=False)[:, 0]

    def compute_metrics(self, data, predictions, folder):
        records, pixels = {}, {}
        for name, group in self.categories:
            save_dir = folder / "maps" / name if self.args.save_maps else None
            records[name], pixels[name] = score_category(
                predictions, len(group), data.pixel_metrics, save_dir
            )
        if world_size() > 1:
            shards = [None] * world_size()
            dist.all_gather_object(shards, (records, pixels))
            for shard, values in shards:
                records.update(shard)
                pixels.update(values)
        if rank() != 0:
            return []
        results, indices, scores = summarize(data.classes, records, pixels)
        write_csv(
            folder / "metrics.csv",
            ({"class": name, **values} for name, values in results.items()),
        )
        write_csv(
            folder / "scores.csv",
            (
                dict(
                    index=i,
                    image=data.samples[i].image.relative_to(self.args.data_dir),
                    anomaly=int(data.samples[i].anomaly),
                    score=s,
                )
                for i, s in zip(indices, scores)
            ),
        )
        print(f"{folder}  mAD {100 * results['average']['mad']:.2f}%", flush=True)
        return [results["average"]]

    def benchmark_batches(self):
        size = self.args.batch_size or 64
        images = torch.randn(size, 3, SIZE, SIZE, device=self.device)
        labels = torch.arange(size, device=self.device) % len(self.classes)
        while True:
            yield Batch(images, labels)

    def reduce_scores(self, scores):
        def scale(x):
            return (x - x.min()) / (x.max() - x.min() + 1e-8)

        values = scores.flatten(1)
        return scale(values.amax(1) - values.amin(1)) + scale(values.sum(1))

    def report(self, output, results):
        summary = []
        for (solver, tau, steps), rows in results.items():
            row = dict(solver=solver, tau=tau, steps=steps, nfe=steps * NFE[solver])
            if self.args.task == "fps":
                row.update(
                    device=torch.cuda.get_device_name()
                    if self.device.type == "cuda"
                    else "cpu",
                    precision=self.args.precision,
                    batch_size=self.args.batch_size or 64,
                    iterations=self.args.iterations,
                    fps=rows[0]["fps"],
                )
                print(row)
            else:
                row.update(rows[0])
                base = results.get((solver, tau, 1))
                row["delta_mad_pp"] = (
                    100 * (row["mad"] - base[0]["mad"]) if base else None
                )
            summary.append(row)
        write_csv(
            output / ("fps.csv" if self.args.task == "fps" else "summary.csv"), summary
        )


def score_category(predictions, count, pixel, save_dir):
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
        batch, maps = next(predictions)
        maps = maps.float().cpu().numpy()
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
