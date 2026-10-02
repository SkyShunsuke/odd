import torch
import torch.nn as nn

from .efficientnet import build_efficient


def get_normalization_func(normalization_method=None):
    if normalization_method is None:
        return nn.Identity()
    elif normalization_method == "instance":
        def norm_fn(x):
            x_mu = x.mean(dim=(1,2,3), keepdim=True)
            x_sigma = x.std(dim=(1,2,3), keepdim=True)
            return (x - x_mu) / (x_sigma + 1e-8)
        return norm_fn
    elif normalization_method == "batch":
        def norm_fn(x):
            x_mu = x.mean(dim=(0,2,3), keepdim=True)
            x_sigma = x.std(dim=(0,2,3), keepdim=True)
            return (x - x_mu) / (x_sigma + 1e-8)
        return norm_fn
    else:
        raise ValueError(f"Unsupported normalization method: {normalization_method}")


def get_backbone_feature_shape(model_name):
    if model_name == "efficientnet-b4":
        return (272, 32, 32)
    else:
        raise ValueError(f"Unsupported model type: {model_name}")


def get_backbone(**kwargs):
    model_name = kwargs['model_name']
    if 'efficientnet' in model_name:
        net = build_efficient(**kwargs)
        # outstrides [2, 4, 8, 16] at 256px input -> fuse all blocks at 32x32
        return BackboneWrapper(net, scale_factors=[0.25, 0.5, 1.0, 2.0])
    else:
        raise ValueError(f"Invalid backbone model: {model_name}")


class BackboneWrapper(nn.Module):
    """Runs the backbone and concatenates its multi-scale feature maps
    (resampled to a common resolution) into a single latent tensor."""

    def __init__(self, backbone, scale_factors=None, target_size=None):
        super(BackboneWrapper, self).__init__()
        self.backbone = backbone
        self.scale_factors = scale_factors
        self.target_size = target_size
        assert scale_factors is not None or target_size is not None, "Either scale_factors or target_size must be provided"

        self.downsamples = nn.ModuleList()
        if scale_factors is not None:
            for scale_factor in scale_factors:
                self.downsamples.append(nn.Upsample(scale_factor=scale_factor, mode='bilinear'))
        elif target_size is not None:
            for _ in range(len(self.backbone.outblocks)):
                self.downsamples.append(nn.Upsample(size=target_size, mode='bilinear'))

    def forward(self, x):
        out = self.backbone(x)
        if isinstance(out, dict):
            y = out["features"]
        else:
            y = out
        concat_y = torch.cat([downsample(y[i]) for i, downsample in enumerate(self.downsamples)], dim=1)
        return concat_y, y
