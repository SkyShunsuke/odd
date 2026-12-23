"""Frozen MAR KL-16 autoencoder for 256 × 256 RGB images."""

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F

from ..datasets.download import fetch, verify

WEIGHTS = {
    "url": "https://huggingface.co/xwen99/mar-vae-kl16/resolve/cc92c6872af17ade1c8d2adb61f435bcbd22ff72/kl16.ckpt",
    "sha256": "34ce001bcfffb7af67ec8af1e683a30d7bd45760855ddc7deedc1330f2cfd38f",
}
SCALE = 0.18215


def norm(channels):
    return nn.GroupNorm(32, channels, eps=1e-6)


class Residual(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.norm1 = norm(inputs)
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1)
        self.norm2 = norm(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1)
        self.nin_shortcut = (
            nn.Conv2d(inputs, outputs, 1) if inputs != outputs else nn.Identity()
        )

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        return self.nin_shortcut(x) + self.conv2(F.silu(self.norm2(h)))


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = norm(512)
        self.q = nn.Conv2d(512, 512, 1)
        self.k = nn.Conv2d(512, 512, 1)
        self.v = nn.Conv2d(512, 512, 1)
        self.proj_out = nn.Conv2d(512, 512, 1)

    def forward(self, x):
        h = self.norm(x)
        q, k, v = (
            layer(h).flatten(2).transpose(1, 2) for layer in (self.q, self.k, self.v)
        )
        out = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj_out(out.transpose(1, 2).reshape_as(x))


def middle():
    return nn.Sequential(
        OrderedDict(
            block_1=Residual(512, 512),
            attn_1=SpatialAttention(),
            block_2=Residual(512, 512),
        )
    )


class Stage(nn.Module):
    """Preserve the original checkpoint's block and resampling names."""

    def __init__(self, inputs, outputs, level, *, decoding=False):
        super().__init__()
        self.block = nn.ModuleList(
            [Residual(inputs, outputs), Residual(outputs, outputs)]
        )
        self.attn = nn.ModuleList()
        if decoding:
            self.block.append(Residual(outputs, outputs))
            if level > 0:
                self.upsample = nn.Sequential(
                    OrderedDict(conv=nn.Conv2d(outputs, outputs, 3, padding=1))
                )
        elif level == 4:
            self.attn.extend([SpatialAttention(), SpatialAttention()])
        else:
            self.downsample = nn.Sequential(
                OrderedDict(conv=nn.Conv2d(outputs, outputs, 3, stride=2))
            )

    def forward(self, x):
        for i, block in enumerate(self.block):
            x = block(x)
            if self.attn:
                x = self.attn[i](x)
        if hasattr(self, "downsample"):
            x = self.downsample(F.pad(x, (0, 1, 0, 1)))
        if hasattr(self, "upsample"):
            x = self.upsample(F.interpolate(x, scale_factor=2, mode="nearest"))
        return x


class KL16(nn.Module):
    """Encode the posterior mean and invert its scaling before decoding."""

    def __init__(self):
        super().__init__()
        widths = [128, 128, 256, 256, 512]
        down = [Stage(widths[max(i - 1, 0)], w, i) for i, w in enumerate(widths)]
        up = [
            (str(i), Stage(widths[min(i + 1, 4)], widths[i], i, decoding=True))
            for i in reversed(range(5))
        ]
        self.encoder = nn.Sequential(
            OrderedDict(
                conv_in=nn.Conv2d(3, 128, 3, padding=1),
                down=nn.Sequential(*down),
                mid=middle(),
                norm_out=norm(512),
                act=nn.SiLU(),
                conv_out=nn.Conv2d(512, 32, 3, padding=1),
            )
        )
        self.quant_conv = nn.Conv2d(32, 32, 1)
        self.post_quant_conv = nn.Conv2d(16, 16, 1)
        self.decoder = nn.Sequential(
            OrderedDict(
                conv_in=nn.Conv2d(16, 512, 3, padding=1),
                mid=middle(),
                up=nn.Sequential(OrderedDict(up)),
                norm_out=norm(128),
                act=nn.SiLU(),
                conv_out=nn.Conv2d(128, 3, 3, padding=1),
            )
        )

    @torch.no_grad()
    def encode(self, rgb):
        """Map RGB in [0, 1] to scaled 16 × 16 × 16 latent grids."""
        moments = self.quant_conv(self.encoder(rgb * 2 - 1))
        return moments.chunk(2, dim=1)[0] * SCALE

    @torch.no_grad()
    def decode(self, z):
        """Map scaled latents to displayable RGB in [0, 1]."""
        rgb = self.decoder(self.post_quant_conv(z / SCALE))
        return ((rgb + 1) / 2).clamp(0, 1)


def load_vae(cache, weights=None):
    """Load only the verified KL-16 weights used for the latent experiments."""
    if weights is None:
        weights = fetch(WEIGHTS, cache)
    else:
        verify(weights, WEIGHTS["sha256"])
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model = KL16()
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False)
