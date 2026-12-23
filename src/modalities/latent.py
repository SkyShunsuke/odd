"""Single-category image experiment with latents cached on the CPU."""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from ..datasets.image import MEAN, STD, ImageDataset
from ..models.dit import DiT
from .base import Batch
from .image import Image


class CachedImage(Image):
    """Use the shared trainer and image metrics without repeated VAE calls."""

    def build_model(self):
        return DiT(len(self.classes), **self.cfg["model"])

    def build_dataset(self, split):
        return self.train_pairs if split == "train" else self.test_set

    def encode(self, x, condition):
        return x, condition

    def batches(self, data):
        yield from self.test_batches

    @torch.no_grad()
    def cache(self, vae, split, batch_size, limit=None):
        """Limit applies per label for a balanced test preview. Full runs use every image."""
        args = self.args
        if not args.category:
            raise ValueError("Select one category for the notebook")
        data = ImageDataset(
            args.dataset,
            args.data_dir,
            split,
            args.category,
            args.meta_dir,
            args.image_only,
        )
        if limit is not None:
            rng = np.random.default_rng(args.seed)
            groups = [False] if split == "train" else [False, True]
            samples = []
            for anomaly in groups:
                group = [s for s in data.samples if s.anomaly == anomaly]
                indices = rng.choice(len(group), min(limit, len(group)), replace=False)
                samples.extend(group[i] for i in sorted(indices))
            data.samples = samples
            data.ranges = [range(len(samples))]
        if split == "test":
            if len({s.anomaly for s in data.samples}) != 2:
                raise ValueError("Evaluation needs normal and anomalous examples")
            self.test_set = data
            self.categories = list(zip(data.classes, data.ranges))
            self.test_batches = []
        latents, labels = [], []
        for batch in DataLoader(data, batch_size=batch_size, shuffle=False):
            if split == "train":
                images, ids = batch
            else:
                images, ids = batch.pop("image"), batch["class"]
            rgb = (images * STD + MEAN).to(self.device)
            if split == "train" and not latents:
                self.train_sample = rgb[:1].cpu().clone()
            z = vae.encode(rgb).cpu()
            latents.append(z)
            labels.append(ids)
            if split == "test":
                self.test_batches.append(Batch(z, ids, batch))
        z = torch.cat(latents)
        if split == "train":
            self.train_pairs = TensorDataset(z, torch.cat(labels))
        return z
