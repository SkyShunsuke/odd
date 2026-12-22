"""Velocity DiT over frame–joint pairs, time steps or Point-MAE groups."""

import math

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from .dit import Block, TimeEmbedding, modulate
from .flow import flow_loss
from .train import learning_rate
from .utils import save_checkpoint, write_csv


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


def fit(model, dataset, cfg, device, run, workers, save_every=0):
    """Optimize one modality with its archived schedule and save inference weights."""
    options = cfg["train"].copy()
    if cfg["dataset"] == "ucr" and cfg["protocol"] == "paper":
        options["batch"] = min(options["batch"], len(dataset))
    batch = options["batch"]
    loader = DataLoader(
        dataset,
        batch_size=batch,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    if len(loader) == 0:
        raise ValueError(
            f"Need at least {batch} training windows. Found {len(dataset)}"
        )
    if options.get("min_updates"):
        options["epochs"] = max(
            options["epochs"], math.ceil(options["min_updates"] / len(loader))
        )
        options["warmup_epochs"] = max(1, options["epochs"] // 20)
    cfg = {**cfg, "train": options}
    (run / "train.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    schedule = options["schedule"]
    if schedule == "step":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"]
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(), lr=options.get("lr", options.get("lr_start"))
        )
    decay = options.get("ema")
    ema = (
        {k: v.detach().clone() for k, v in model.state_dict().items()}
        if decay
        else None
    )
    micro = options.get("micro", batch)
    model.train()
    for epoch in range(1, options["epochs"] + 1):
        loss_sum = torch.zeros((), device=device)
        for step, (x, context) in enumerate(loader, 1):
            if schedule == "cosine":
                lr = learning_rate(
                    (epoch - 1) * len(loader) + step, len(loader), options
                )
            else:
                lr = options["lr"] * options["gamma"] ** (
                    (epoch - 1) // options.get("step_size", 1)
                )
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            for xb, cb in zip(x.split(micro), context.split(micro)):
                with torch.autocast(
                    device.type,
                    dtype=torch.bfloat16,
                    enabled=options["precision"] == "bf16",
                ):
                    loss = flow_loss(
                        model, xb.to(device), cb.to(device), **cfg.get("flow", {})
                    )
                loss = loss * len(xb) / batch
                loss.backward()
                loss_sum += loss.detach()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                options.get("clip", math.inf),
                error_if_nonfinite=True,
            )
            optimizer.step()
            if ema is not None:
                for key, value in model.state_dict().items():
                    ema[key].lerp_(value, 1 - decay)
        avg = loss_sum.item() / len(loader)
        write_csv(
            run / "train.csv", [dict(epoch=epoch, loss=avg, lr=lr)], append=epoch > 1
        )
        if epoch == 1 or epoch % 10 == 0:
            print(f"{run} epoch {epoch}/{options['epochs']} loss {avg:.6f}", flush=True)
        final = epoch == options["epochs"]
        selected = epoch == cfg["eval"].get("epoch")
        if final or selected or (save_every and epoch % save_every == 0):
            path = run / ("final.pth" if final else f"epoch{epoch}.pth")
            save_checkpoint(
                path, model=ema or model.state_dict(), epoch=epoch, config=cfg
            )
