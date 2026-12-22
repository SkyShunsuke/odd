"""Velocity DiT over frame–joint pairs, time steps or Point-MAE groups."""

import torch
from torch import nn

from .dit import Block, TimeEmbedding, modulate


class TokenDiT(nn.Module):
    """Operate on (batch, tokens, channels) with optional machine IDs or XYZ centers."""

    def __init__(self, kind, width, depth, heads, channels, length=None, classes=None):
        super().__init__()
        self.input = nn.Linear(channels, width)
        self.geometry = None
        if kind == "cloud":
            self.geometry = nn.Sequential(
                nn.Linear(3, 128), nn.GELU(), nn.Linear(128, width)
            )
        elif kind == "pose":
            self.position = nn.Parameter(torch.empty(1, length, width))
        else:
            freq = 10000 ** (
                -torch.arange(width // 2, dtype=torch.float64) / (width // 2)
            )
            angle = torch.arange(length)[:, None] * freq
            self.position = nn.Parameter(
                torch.cat([angle.sin(), angle.cos()], dim=-1).float()[None]
            )
        self.time = TimeEmbedding(width)
        self.labels = nn.Embedding(classes, width) if classes else None
        self.blocks = nn.ModuleList(
            Block(width, heads, fused=kind == "cloud") for _ in range(depth)
        )
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(width, channels)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        if kind == "pose":
            nn.init.normal_(self.position, std=0.02)
        if classes:
            nn.init.normal_(self.labels.weight, std=0.02)
        for layer in (self.time.mlp[0], self.time.mlp[2]):
            nn.init.normal_(layer.weight, std=0.02)
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.output.weight)

    def forward(self, x, t, context):
        position = (
            self.geometry(context) if self.geometry is not None else self.position
        )
        hidden = self.input(x) + position
        condition = self.time(t)
        if self.labels is not None:
            condition = condition + self.labels(context)
        for block in self.blocks:
            hidden = block(hidden, condition)
        shift, scale = self.modulation(condition).chunk(2, dim=-1)
        return self.output(modulate(self.norm(hidden), shift, scale))
