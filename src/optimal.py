"""Empirical patch velocity for the memorization experiment in Figure 2(e)."""

import torch
from torch import nn
from torch.utils.data import DataLoader


class PatchVelocity(nn.Module):
    """Compute Eq. 4 over every training patch using a chunked softmax."""

    def __init__(self, patches, chunk_size=4096):
        super().__init__()
        self.register_buffer("patches", patches, persistent=False)
        self.chunk = chunk_size

    @classmethod
    @torch.no_grad()
    def from_dataset(cls, backbone, dataset, device, workers, batch_size):
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers)
        count = len(dataset) * backbone.resolution**2
        patches = torch.empty(count, 272, device=device)
        start = 0
        for batch in loader:
            features = backbone(batch["image"].to(device))
            flat = features.permute(0, 2, 3, 1).reshape(-1, 272)
            patches[start : start + len(flat)] = flat
            start += len(flat)
        return cls(patches)

    def posterior_mean(self, query, t):
        # The query norm cancels in the softmax. Rescale each partial sum to
        # the running maximum so all reference blocks share one denominator.
        maximum = query.new_full((len(query), 1), -torch.inf)
        normalizer = torch.zeros_like(maximum)
        weighted = torch.zeros_like(query)
        for refs in self.patches.split(self.chunk):
            logits = (query @ refs.T - 0.5 * t * refs.square().sum(1)) * (
                t / (1 - t).square()
            )
            new_max = torch.maximum(maximum, logits.amax(1, keepdim=True))
            scale = (maximum - new_max).exp()
            weights = (logits - new_max).exp()
            normalizer = normalizer * scale + weights.sum(1, keepdim=True)
            weighted = weighted * scale + weights @ refs
            maximum = new_max
        return weighted / normalizer

    def forward(self, x, times, labels):
        # The solver uses a shared time and a single pool of all categories.
        t = times[0]
        flat = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
        means = [self.posterior_mean(query, t) for query in flat.split(self.chunk)]
        velocity = (torch.cat(means) - flat) / (1 - t)
        return velocity.view(len(x), *x.shape[2:], -1).permute(0, 3, 1, 2)
