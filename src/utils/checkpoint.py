"""Portable inference and training checkpoints."""

import csv

import torch

from ..models.dit import load_weights
from .distributed import rank
from .logging import write_csv


def save_checkpoint(path, **state):
    """Replace a checkpoint only once the new file has been fully written."""
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def restore(model, modality, path):
    """Validate model and dataset information when present in an older checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = state.get("config", {})
    architecture = modality.cfg["model"]
    if state.get("architecture", config.get("model", architecture)) != architecture:
        raise ValueError("Checkpoint architecture differs from the requested model")
    if state.get("classes", modality.classes) != modality.classes:
        raise ValueError("Checkpoint class order differs from the requested dataset")
    if config.get("dataset", modality.args.dataset) != modality.args.dataset:
        raise ValueError("Checkpoint dataset differs from the requested dataset")
    if not set(modality.entities).issubset(config.get("entities", modality.entities)):
        raise ValueError("Requested entities absent from training split")
    load_weights(model, state)
    return state


def inference_path(run, args):
    """Check for weights before loading a backbone or constructing a large model."""
    path = args.checkpoint or run / f"{args.snapshot}.pth"
    if path.is_file():
        return path
    if args.epoch and (run / "final.pth").is_file():
        # The last epoch is always stored as final.pth.
        final = torch.load(
            run / "final.pth", map_location="cpu", weights_only=True, mmap=True
        )
        if final.get("epoch") == args.epoch:
            return run / "final.pth"
    raise FileNotFoundError(f"Missing {path}. Train first or pass --checkpoint.")


def resume(model, modality, optimizer, ema):
    args, run = modality.args, modality.run
    state = restore(model, modality, args.resume)
    if "optimizer" not in state:
        raise ValueError("Resume requires a training checkpoint such as latest.pth")
    if state["seed"] != args.seed or state["flow"] != modality.cfg["flow"]:
        raise ValueError("Resume requires the original training seed and flow schedule")
    optimizer.load_state_dict(state["optimizer"])
    if ema is not None:
        for key, value in state["ema"].items():
            ema[key].copy_(value)
    if "rng" in state:
        torch.set_rng_state(state["rng"])
        if modality.device.type == "cuda" and "cuda_rng" in state:
            torch.cuda.set_rng_state(state["cuda_rng"])
    # History can extend beyond the last periodic checkpoint.
    history = run / "train.csv"
    if rank() == 0 and history.exists():
        with history.open() as file:
            rows = [
                row
                for row in csv.DictReader(file)
                if int(row["epoch"]) <= state["epoch"]
            ]
        if rows:
            write_csv(history, rows)
    return state["epoch"] + 1


def save_epoch(model, optimizer, ema, epoch, modality, cfg):
    """Keep optimizer state for resuming and EMA weights for inference."""
    args, device, run = modality.args, modality.device, modality.run
    options = cfg["train"]
    metadata = dict(
        classes=modality.classes,
        architecture=cfg["model"],
        seed=args.seed,
        flow=cfg["flow"],
        config=cfg,
    )
    if options.get("save_every") and epoch % options["save_every"] == 0:
        state = dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            ema=ema,
            epoch=epoch,
            rng=torch.get_rng_state(),
            **metadata,
        )
        if device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state()
        save_checkpoint(run / "latest.pth", **state)
    final = epoch == options["epochs"]
    if (
        final
        or epoch == cfg["eval"].get("epoch")
        or (args.save_every and epoch % args.save_every == 0)
    ):
        path = run / ("final.pth" if final else f"epoch{epoch}.pth")
        save_checkpoint(path, model=ema or model.state_dict(), epoch=epoch, **metadata)
