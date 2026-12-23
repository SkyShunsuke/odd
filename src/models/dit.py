"""Class-conditioned velocity DiT following Peebles and Xie (2023)."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def position_embedding(grid, width):
    """Initialize a trainable 2D embedding with horizontal and vertical sinusoids."""
    coords = torch.arange(grid, dtype=torch.float64)
    freqs = 10000 ** (-torch.arange(width // 4, dtype=torch.float64) / (width // 4))
    axes = torch.meshgrid(coords, coords, indexing="xy")
    angles = [axis.reshape(-1, 1) * freqs for axis in axes]
    return torch.cat(
        [f(a) for a in angles for f in (torch.sin, torch.cos)], -1
    ).float()[None]


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        freqs = torch.exp(-math.log(10000) * torch.arange(128) / 128)
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, t):
        phase = 1000 * t[:, None] * self.freqs
        return self.mlp(torch.cat([phase.cos(), phase.sin()], dim=1))


class Attention(nn.Module):
    def __init__(self, width, heads, *, fused=False):
        super().__init__()
        self.heads = heads
        self.fused = fused
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        batch, tokens, width = x.shape
        qkv = self.qkv(x).view(batch, tokens, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        if self.fused:
            y = F.scaled_dot_product_attention(q, k, v)
        else:
            y = F.scaled_dot_product_attention(
                q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1)
            ).view_as(q)
        return self.proj(y.transpose(1, 2).reshape_as(x))


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class Block(nn.Module):
    """AdaLN-Zero attention and MLP residuals."""

    def __init__(self, width, heads, *, fused=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(width, heads, fused=fused)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * width, width),
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, x, condition):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN_modulation(
            condition
        ).chunk(6, dim=1)
        x = x + gate1[:, None] * self.attn(modulate(self.norm1(x), shift1, scale1))
        return x + gate2[:, None] * self.mlp(modulate(self.norm2(x), shift2, scale2))


class DiT(nn.Module):
    """Predict velocity on a square grid of image features or VAE latents."""

    def __init__(
        self, classes, depth, width, heads, patch=2, resolution=32, channels=272
    ):
        super().__init__()
        if width % heads or width % 4 or resolution % patch:
            raise ValueError(
                "Width must divide into heads and quarters, resolution into patches"
            )
        self.patch = patch
        self.grid = resolution // patch
        self.channels = channels
        self.patch_embed = nn.Conv2d(channels, width, patch, stride=patch)
        self.t_embedder = TimeEmbedding(width)
        self.labels = nn.Embedding(classes, width)
        self.pos_embed = nn.Parameter(position_embedding(self.grid, width))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(width, patch * patch * channels)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.initialize_weights()

    def initialize_weights(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.patch_embed.weight.flatten(1))
        nn.init.zeros_(self.patch_embed.bias)
        nn.init.normal_(self.labels.weight, std=0.02)
        for layer in (self.t_embedder.mlp[0], self.t_embedder.mlp[2]):
            nn.init.normal_(layer.weight, std=0.02)
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.output.weight)

    def forward(self, x, t, labels):
        condition = self.t_embedder(t) + self.labels(labels)
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        for block in self.blocks:
            tokens = block(tokens, condition)
        shift, scale = self.modulation(condition).chunk(2, dim=1)
        patches = self.output(modulate(self.norm(tokens), shift, scale))
        g, p = self.grid, self.patch
        patches = patches.view(len(x), g, g, p, p, self.channels)
        return patches.permute(0, 5, 1, 3, 2, 4).reshape_as(x)


def load_weights(model, checkpoint):
    """Accept ODD and FlowAD model dictionaries, including DDP checkpoints."""
    state = checkpoint.get("model", checkpoint)
    replacements = {
        "x_embedder.proj": "patch_embed",
        "y_embedder.embedding_table": "labels",
        "mlp.fc1": "mlp.0",
        "mlp.fc2": "mlp.2",
        "final_layer.linear": "output",
        "final_layer.adaLN_modulation": "modulation",
    }
    weights = {}
    for key, tensor in state.items():
        key = key.removeprefix("module.").removeprefix("model.")
        # Older runs saved an unused token projection, camera embedding and solver copy.
        if key.startswith(
            ("x_embedder_linear.", "v_embedder.", "solver.velocity_model.")
        ):
            continue
        for old, new in replacements.items():
            key = key.replace(old, new)
        weights[key] = tensor
    model.load_state_dict(weights)
