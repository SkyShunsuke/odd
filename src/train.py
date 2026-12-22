"""Normal-only flow matching with gradient accumulation and optional DDP."""

import csv
import math
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .dit import load_weights
from .flow import flow_loss
from .utils import rank, read_checkpoint, save_checkpoint, world_size, write_csv


def learning_rate(step, iterations, config):
    """Linear warmup followed by cosine decay, indexed by optimizer update."""
    warmup = iterations * config["warmup_epochs"]
    total = iterations * config["epochs"]
    start, peak, end = config["lr_start"], config["lr_peak"], config["lr_end"]
    if step < warmup:
        return start + (peak - start) * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return end + (peak - end) * (1 + math.cos(math.pi * progress)) / 2


def train(model, backbone, dataset, args, config, device, monitor=None):
    options = config["train"]
    flow = config["flow"][args.model]
    batch = options["batch_size"]
    if batch % world_size() or batch < 1:
        raise ValueError("Global batch size must be a positive multiple of world size")
    local_batch = batch // world_size()
    micro = options["micro_batch"]
    if micro < 1 or not 0 <= options["warmup_epochs"] < options["epochs"]:
        raise ValueError(
            "Use a positive micro_batch and fewer warmup epochs than epochs"
        )
    sampler = DistributedSampler(
        dataset, world_size(), rank(), seed=args.seed, drop_last=True
    )
    loader = DataLoader(
        dataset,
        batch_size=local_batch,
        sampler=sampler,
        generator=torch.Generator().manual_seed(args.seed),
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    if not len(loader):
        raise ValueError("Training set is smaller than the global batch size")

    optimizer = torch.optim.Adam(model.parameters(), weight_decay=0, foreach=False)
    network = (
        DistributedDataParallel(model, gradient_as_bucket_view=True)
        if world_size() > 1
        else model
    )
    network.train()
    start = 1
    metadata = dict(
        classes=dataset.classes,
        architecture=config["models"][args.model],
        seed=args.seed,
        flow=flow,
    )
    if args.resume:
        state = read_checkpoint(args.resume, dataset.classes, metadata["architecture"])
        if state["seed"] != args.seed or state["flow"] != flow:
            raise ValueError(
                "Resume requires the original training seed and flow schedule"
            )
        load_weights(model, state)
        optimizer.load_state_dict(state["optimizer"])
        start = state["epoch"] + 1
        del state
        # A run may have logged more epochs than the last periodic checkpoint.
        history = args.run / "train.csv"
        if rank() == 0 and history.exists() and start <= options["epochs"]:
            with history.open() as file:
                rows = [
                    row for row in csv.DictReader(file) if int(row["epoch"]) < start
                ]
            if rows:
                write_csv(history, rows)
    for epoch in range(start, options["epochs"] + 1):
        # Epoch-specific streams make resume independent of previous evaluations.
        sampler.set_epoch(epoch)
        torch.manual_seed(args.seed * 1_000_000 + (epoch - 1) * world_size() + rank())
        losses = torch.zeros((), device=device)
        for step, item in enumerate(loader, 1):
            lr = learning_rate((epoch - 1) * len(loader) + step, len(loader), options)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            images = item["image"].to(device, non_blocking=True)
            labels = item["class"].to(device, non_blocking=True)
            for i in range(0, local_batch, micro):
                sync = world_size() == 1 or i + micro >= local_batch
                with nullcontext() if sync else network.no_sync():
                    features = backbone(images[i : i + micro])
                    with torch.autocast(
                        device.type,
                        dtype=torch.bfloat16,
                        enabled=args.precision == "bf16",
                    ):
                        loss = flow_loss(
                            network, features, labels[i : i + micro], **flow
                        )
                    loss = loss * (len(features) / local_batch)
                    loss.backward()
                    losses += loss.detach()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), options["clip_grad"], error_if_nonfinite=True
            )
            optimizer.step()

        if world_size() > 1:
            dist.all_reduce(losses)
        if rank() == 0:
            mean = losses.item() / (len(loader) * world_size())
            print(
                f"Epoch {epoch}/{options['epochs']}  loss {mean:.6f}  lr {lr:.3g}",
                flush=True,
            )
            write_csv(
                args.run / "train.csv",
                [{"epoch": epoch, "loss": mean, "lr": lr}],
                append=epoch > 1,
            )
            weights = dict(model=model.state_dict(), epoch=epoch, **metadata)
            if options["save_every"] and epoch % options["save_every"] == 0:
                save_checkpoint(
                    args.run / "latest.pth", optimizer=optimizer.state_dict(), **weights
                )
            if epoch == options["epochs"]:
                save_checkpoint(args.run / "final.pth", **weights)
        if world_size() > 1:
            dist.barrier()
        if monitor and options["eval_every"] and epoch % options["eval_every"] == 0:
            monitor(epoch)
            network.train()
