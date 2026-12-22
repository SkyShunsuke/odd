"""Frozen Point-MAE through block four, adapted from iCAN-SZU/MC3D-AD."""

import torch
import torch.nn as nn


def fps(xyz: torch.Tensor, n_samples: int):
    """Iterative farthest point sampling. xyz: (B, N, 3). Returns (centers, idx)."""
    B, N, _ = xyz.shape
    device = xyz.device
    idx = torch.zeros(B, n_samples, dtype=torch.long, device=device)
    dist = torch.full((B, N), float("inf"), device=device)
    farthest = torch.zeros(
        B, dtype=torch.long, device=device
    )  # CUDA kernel starts at 0
    batch = torch.arange(B, device=device)
    for i in range(n_samples):
        idx[:, i] = farthest
        centroid = xyz[batch, farthest].unsqueeze(1)  # (B,1,3)
        d = ((xyz - centroid) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        farthest = dist.argmax(-1)
    centers = xyz[batch.unsqueeze(1), idx]
    return centers, idx


def knn_indices(ref: torch.Tensor, query: torch.Tensor, k: int, chunk: int = 512):
    """Exact kNN indices of `query` (B,G,3) into `ref` (B,N,3), sorted by distance."""
    out = []
    for s in range(0, query.shape[1], chunk):
        d = torch.cdist(query[:, s : s + chunk], ref)  # (B,c,N)
        out.append(d.topk(k, dim=-1, largest=False).indices)
    return torch.cat(out, dim=1)  # (B,G,k)


class Group(nn.Module):
    def __init__(self, num_group, group_size):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size

    def forward(self, xyz):
        """xyz: (B, N, 3) -> neighborhood (B,G,M,3) centered, center (B,G,3),
        ori_idx (B,G,M), center_idx (B,G)."""
        center, center_idx = fps(xyz.contiguous().float(), self.num_group)
        idx = knn_indices(xyz, center, self.group_size)  # (B,G,M)
        B = xyz.shape[0]
        batch = torch.arange(B, device=xyz.device).view(B, 1, 1)
        neighborhood = xyz[batch, idx]  # (B,G,M,3)
        neighborhood = neighborhood - center.unsqueeze(2)
        return neighborhood, center, idx, center_idx


class Encoder(nn.Module):
    def __init__(self, encoder_channel):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1),
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, encoder_channel, 1),
        )

    def forward(self, point_groups):
        bs, g, n, _ = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, 3)
        feature = self.first_conv(point_groups.transpose(2, 1))
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]
        feature = torch.cat([feature_global.expand(-1, -1, n), feature], dim=1)
        feature = self.second_conv(feature)
        feature_global = torch.max(feature, dim=2, keepdim=False)[0]
        return feature_global.reshape(bs, g, self.encoder_channel)


class Mlp(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, 4 * width)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * width, width)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.scale = (width // heads) ** -0.5
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        batch, groups, width = x.shape
        qkv = self.qkv(x).view(batch, groups, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        weights = ((q * self.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
        return self.proj((weights @ v).transpose(1, 2).reshape_as(x))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = Mlp(width)
        self.attn = Attention(width, heads)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TransformerEncoder(nn.Module):
    def __init__(self, width, depth, heads):
        super().__init__()
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))

    def forward(self, x, pos):
        for block in self.blocks:
            x = block(x + pos)
        return x


class PointTransformer(nn.Module):
    """Extract 384-dimensional group tokens from the fourth encoder block."""

    def __init__(self, group_size=128, num_group=4096):
        super().__init__()
        self.group_divider = Group(num_group, group_size)
        self.encoder = Encoder(encoder_channel=384)
        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128), nn.GELU(), nn.Linear(128, 384)
        )
        self.blocks = TransformerEncoder(width=384, depth=4, heads=6)
        self.norm = nn.LayerNorm(384)

    def load_model_from_ckpt(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = {
            k.removeprefix("module.").removeprefix("MAE_encoder."): v
            for k, v in ckpt["base_model"].items()
        }
        # Later transformer blocks and classification heads are unused.
        missing = self.load_state_dict(state, strict=False).missing_keys
        if missing:
            raise RuntimeError(f"Point-MAE checkpoint missing keys {missing}")

    @torch.no_grad()
    def forward(self, pts):
        """pts: (B, N, 3) registered cloud -> tokens (B, G, 384), center, ori_idx, center_idx."""
        neighborhood, center, ori_idx, center_idx = self.group_divider(pts)
        x = self.encoder(neighborhood)  # (B,G,384)
        pos = self.pos_embed(center)
        tokens = self.norm(self.blocks(x, pos))
        return tokens, center, ori_idx, center_idx
