"""Rectified flow on features. FlowAD time t runs from noise to data (t = 1 - tau)."""

import torch
from torch.nn import functional as F

NFE = {"euler": 1, "midpoint": 2, "heun": 2, "rk4": 4}


def flow_loss(model, clean, labels, schedule="uniform", mu=-2.1972246, sigma=0.35):
    """Regress the noise-to-data velocity on interpolated normal features."""
    noise = torch.randn_like(clean)
    if schedule == "uniform":
        t = torch.rand(len(clean), device=clean.device)
    elif schedule == "logistic":
        t = (torch.randn(len(clean), device=clean.device) * sigma + mu).sigmoid()
    else:
        raise ValueError(f"Unknown time schedule {schedule}")
    weight = t.view(len(clean), *([1] * (clean.ndim - 1)))
    x = weight * clean + (1 - weight) * noise
    velocity = model(x, t, labels)
    return (velocity - (clean - noise)).square().mean()


def reconstruct(model, clean, labels, noise, tau=0.9, steps=1, solver="euler"):
    """One Euler step gives Eq. 14. Other settings integrate on a uniform time grid."""
    if not 0 < tau <= 1 or steps < 1 or solver not in NFE:
        raise ValueError("Expected 0 < tau <= 1, positive steps and a supported solver")
    times = torch.linspace(1 - tau, 1, steps + 1, device=clean.device)
    x = times[0] * clean + (1 - times[0]) * noise
    for start, end in zip(times[:-1], times[1:]):
        dt = end - start
        t = start.expand(len(x))
        k1 = model(x, t, labels)
        if solver == "euler":
            velocity = k1
        elif solver == "heun":
            k2 = model(x + dt * k1, end.expand_as(t), labels)
            velocity = (k1 + k2) / 2
        else:
            mid = ((start + end) / 2).expand_as(t)
            k2 = model(x + dt / 2 * k1, mid, labels)
            if solver == "midpoint":
                velocity = k2
            else:
                k3 = model(x + dt / 2 * k2, mid, labels)
                k4 = model(x + dt * k3, end.expand_as(t), labels)
                velocity = (k1 + 2 * k2 + 2 * k3 + k4) / 6
        x = x + dt * velocity
    return x


def anomaly_maps(clean, prediction, size):
    """Sum squared residuals over channels and resize to image coordinates."""
    error = (prediction - clean).square().sum(1, keepdim=True)
    return F.interpolate(error, size, mode="bilinear", align_corners=False)[:, 0]
