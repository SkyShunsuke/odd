"""Normal-only flow matching with microbatches, EMA and optional DDP."""

import math
from collections import defaultdict
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from ..utils.checkpoint import resume, save_epoch
from ..utils.distributed import rank, world_size
from ..utils.logging import write_csv, write_settings
from .evaluate import evaluate
from .flow import flow_loss


def learning_rate(step, iterations, config):
    """Compute the learning rate for a one-based optimizer step."""
    if config.get("schedule", "cosine") in ("step", "exponential"):
        epoch = (step - 1) // iterations
        return config["lr"] * config["gamma"] ** (epoch // config.get("step_size", 1))
    warmup = iterations * config["warmup_epochs"]
    total = iterations * config["epochs"]
    start, peak, end = config["lr_start"], config["lr_peak"], config["lr_end"]
    if step < warmup:
        return start + (peak - start) * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return end + (peak - end) * (1 + math.cos(math.pi * progress)) / 2


def training_loader(dataset, options, args, device):
    """Preserve epoch-seeded image sampling and the continuous token shuffle stream."""
    if options.get("cap_batch"):
        options["batch_size"] = min(options["batch_size"], len(dataset))
    batch = options["batch_size"]
    if batch % world_size() or batch < 1:
        raise ValueError("Global batch size must be a positive multiple of world size")
    sampler = generator = None
    if options.get("epoch_seeded") or world_size() > 1:
        sampler = DistributedSampler(
            dataset, world_size(), rank(), seed=args.seed, drop_last=True
        )
        generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=batch // world_size(),
        shuffle=sampler is None,
        sampler=sampler,
        generator=generator,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    if not len(loader):
        raise ValueError(f"Need {batch} training samples. Found {len(dataset)}")
    if options.get("min_updates"):
        options["epochs"] = max(
            options["epochs"], math.ceil(options["min_updates"] / len(loader))
        )
        options["warmup_epochs"] = max(1, options["epochs"] // 20)
    if (
        options.get("micro_batch", batch) < 1
        or not 0 <= options.get("warmup_epochs", 0) < options["epochs"]
    ):
        raise ValueError(
            "Use a positive micro_batch and fewer warmup epochs than epochs"
        )
    return loader


def train_epoch(network, modality, loader, optimizer, options, ema, epoch):
    """Take one optimizer step per local batch, accumulating weighted microbatches."""
    args, device = modality.args, modality.device
    micro = options.get("micro_batch", loader.batch_size)
    network.train()
    if isinstance(loader.sampler, DistributedSampler):
        loader.sampler.set_epoch(epoch)
        torch.manual_seed(args.seed * 1_000_000 + (epoch - 1) * world_size() + rank())
    losses = torch.zeros((), device=device)
    for step, (inputs, conditions) in enumerate(loader, 1):
        lr = learning_rate((epoch - 1) * len(loader) + step, len(loader), options)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        for i in range(0, len(inputs), micro):
            sync = world_size() == 1 or i + micro >= len(inputs)
            with nullcontext() if sync else network.no_sync():
                x, condition = modality.encode(
                    inputs[i : i + micro].to(device, non_blocking=True),
                    conditions[i : i + micro].to(device, non_blocking=True),
                )
                with torch.autocast(
                    device.type,
                    dtype=torch.bfloat16,
                    enabled=args.precision == "bf16",
                ):
                    loss = flow_loss(network, x, condition, **modality.cfg["flow"])
                loss = loss * len(x) / len(inputs)
                loss.backward()
                losses += loss.detach()
        torch.nn.utils.clip_grad_norm_(
            network.parameters(),
            options.get("clip_grad", math.inf),
            error_if_nonfinite=True,
        )
        optimizer.step()
        if ema is not None:
            model = (
                network.module
                if isinstance(network, DistributedDataParallel)
                else network
            )
            for key, value in model.state_dict().items():
                ema[key].lerp_(value, 1 - options["ema"])
    if world_size() > 1:
        dist.all_reduce(losses)
    return losses.item() / (len(loader) * world_size()), lr


def train(model, modality):
    """Optimize one model. Modality code supplies only the dataset and input encoder."""
    args, device, run = modality.args, modality.device, modality.run
    if rank() == 0:
        run.mkdir(parents=True, exist_ok=True)
    data = modality.build_dataset("train")
    cfg = {
        **modality.cfg,
        "train": modality.cfg["train"].copy(),
        "entities": modality.entities,
    }
    options = cfg["train"]
    loader = training_loader(data, options, args, device)
    if options.get("optimizer") == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"]
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=options.get("lr", options.get("lr_start")),
            foreach=False,
        )
    network = (
        DistributedDataParallel(model, gradient_as_bucket_view=True)
        if world_size() > 1
        else model
    )
    decay = options.get("ema")
    ema = (
        {k: v.detach().clone() for k, v in model.state_dict().items()}
        if decay
        else None
    )
    start = resume(model, modality, optimizer, ema) if args.resume else 1
    if rank() == 0:
        write_settings(run / "train.yaml", args, cfg)
    monitor = options.get("eval_every", 0)
    if monitor:
        test = modality.build_dataset("test")

    for epoch in range(start, options["epochs"] + 1):
        avg, lr = train_epoch(network, modality, loader, optimizer, options, ema, epoch)
        if rank() == 0:
            write_csv(
                run / "train.csv",
                [dict(epoch=epoch, loss=avg, lr=lr)],
                append=epoch > 1,
            )
            if (
                epoch == 1
                or epoch % options.get("log_every", 1) == 0
                or epoch == options["epochs"]
            ):
                print(
                    f"{run} epoch {epoch}/{options['epochs']} loss {avg:.6f}",
                    flush=True,
                )
            save_epoch(model, optimizer, ema, epoch, modality, cfg)
        if world_size() > 1:
            dist.barrier()
        if monitor and epoch % monitor == 0:
            results = defaultdict(list)
            output = run / f"epoch{epoch}"
            evaluate(model, modality, test, output, results)
            if rank() == 0:
                modality.report(output, results)
