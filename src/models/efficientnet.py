"""Frozen EfficientNet-B4 through block 21, compatible with EfficientNet-PyTorch."""

import torch
from torch import nn
from torch.nn import functional as F

WEIGHTS = (
    "https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/"
    "1.0/efficientnet-b4-6ed6700e.pth"
)


def swish(x):
    return x * x.sigmoid()


class MBConv(nn.Module):
    """Mobile inverted bottleneck with squeeze and excitation."""

    def __init__(self, inputs, outputs, kernel, stride, expansion):
        super().__init__()
        channels = inputs * expansion
        self.skip = stride == 1 and inputs == outputs
        self.expand = expansion != 1
        if self.expand:
            self._expand_conv = nn.Conv2d(inputs, channels, 1, bias=False)
            self._bn0 = nn.BatchNorm2d(channels, eps=1e-3)

        # Preserve static SAME padding from B4's original 380-pixel grid.
        self.pad = (0, 1, 0, 1) if stride == 2 and kernel == 3 else (kernel // 2,) * 4
        self._depthwise_conv = nn.Conv2d(
            channels, channels, kernel, stride, groups=channels, bias=False
        )
        self._bn1 = nn.BatchNorm2d(channels, eps=1e-3)
        self._se_reduce = nn.Conv2d(channels, inputs // 4, 1)
        self._se_expand = nn.Conv2d(inputs // 4, channels, 1)
        self._project_conv = nn.Conv2d(channels, outputs, 1, bias=False)
        self._bn2 = nn.BatchNorm2d(outputs, eps=1e-3)

    def forward(self, x):
        residual = x
        if self.expand:
            x = swish(self._bn0(self._expand_conv(x)))
        x = swish(self._bn1(self._depthwise_conv(F.pad(x, self.pad))))
        gate = swish(self._se_reduce(F.adaptive_avg_pool2d(x, 1)))
        x = self._bn2(self._project_conv(x * self._se_expand(gate).sigmoid()))
        return x + residual if self.skip else x


class EfficientNetB4(nn.Module):
    """Concatenate blocks 1, 5, 9 and 21 at a common spatial resolution."""

    def __init__(self, resolution=32, weights=None, pretrained=True):
        super().__init__()
        self.resolution = resolution
        self._conv_stem = nn.Conv2d(3, 48, 3, stride=2, bias=False)
        self._bn0 = nn.BatchNorm2d(48, eps=1e-3)
        self._blocks = nn.ModuleList()
        inputs = 48
        # Each stage specifies repeats, output channels, kernel, stride and expansion.
        stages = [
            (2, 24, 3, 1, 1),
            (4, 32, 3, 2, 6),
            (4, 56, 5, 2, 6),
            (6, 112, 3, 2, 6),
            (6, 160, 5, 1, 6),
        ]
        for repeats, outputs, kernel, stride, expansion in stages:
            for i in range(repeats):
                self._blocks.append(
                    MBConv(inputs, outputs, kernel, stride if i == 0 else 1, expansion)
                )
                inputs = outputs

        if pretrained:
            if weights:
                state = torch.load(weights, map_location="cpu", weights_only=True)
            else:
                state = torch.hub.load_state_dict_from_url(
                    WEIGHTS, map_location="cpu", check_hash=True, weights_only=True
                )
            # Discard the classifier and blocks after the last feature tap.
            keys = self.state_dict()
            self.load_state_dict({k: v for k, v in state.items() if k in keys})
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, images):
        x = swish(self._bn0(self._conv_stem(F.pad(images, (0, 1, 0, 1)))))
        features = []
        for i, block in enumerate(self._blocks):
            x = block(x)
            if i in (1, 5, 9, 21):
                features.append(
                    F.interpolate(
                        x, self.resolution, mode="bilinear", align_corners=False
                    )
                )
        return torch.cat(features, dim=1)
