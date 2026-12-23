"""Resolve per-dataset settings for a single ODD command line."""

import argparse
import os
from pathlib import Path

import torch
import yaml

from .core.evaluate import grid
from .core.flow import NFE
from .datasets.image import CLASSES, IMAGE_ONLY
from .modalities import DATASETS


def configuration(args):
    """Merge shared settings, dataset overrides and optional paper settings."""
    args.modality = DATASETS[args.dataset]
    args.config = args.config or Path("configs") / f"{args.modality}.yaml"
    cfg = yaml.safe_load(args.config.read_text())
    if args.modality == "image":
        args.model = args.model or "dit_b"
        models = cfg.pop("models")
        if args.model not in models:
            raise ValueError(f"Unknown model {args.model}. Check {args.config}")
        cfg["model"] = models[args.model]
        cfg["flow"] = cfg["flow"].get(args.model, {})
        cfg["train"].setdefault("epoch_seeded", True)
        cfg["train"].update(cfg.pop("train_overrides", {}).get(args.model, {}))
    else:
        # Allow custom copies of the original combined Table 2 config.
        if "datasets" not in cfg:
            cfg = next(
                (v for v in cfg.values() if args.dataset in v.get("datasets", {})), {}
            )
        if args.dataset not in cfg.get("datasets", {}):
            raise ValueError(f"No settings for {args.dataset} in {args.config}")
        dataset = cfg.pop("datasets")[args.dataset]
        paper = dataset.pop("paper", {})
        for override in (dataset, paper if args.protocol == "paper" else {}):
            for key, value in override.items():
                if isinstance(value, dict):
                    cfg.setdefault(key, {}).update(value)
                else:
                    cfg[key] = value
        for key, new in (
            ("batch", "batch_size"),
            ("micro", "micro_batch"),
            ("clip", "clip_grad"),
        ):
            if key in cfg["train"]:
                cfg["train"][new] = cfg["train"].pop(key)
        for key, new in (("batch", "batch_size"), ("seed", "noise_seed")):
            if key in cfg["eval"]:
                cfg["eval"][new] = cfg["eval"].pop(key)
        if args.modality == "pointcloud":
            cfg["train"].setdefault("optimizer", "adamw")
            if args.dataset == "anomalyshape":
                cfg.setdefault("cache", "shapenet_regbest")
        if args.dataset == "ucr" and args.protocol == "paper":
            cfg["train"].setdefault("cap_batch", True)
        cfg.setdefault("flow", {})
        cfg["train"].setdefault("log_every", 10)
    options = cfg["train"]
    if args.seed is None:
        args.seed = options.get("seed", 0)
    if args.noise_seed is None:
        args.noise_seed = cfg["eval"]["noise_seed"]
    args.precision = args.precision or options.get("precision", "tf32")
    if args.model == "optimal" or (args.device == "cpu" and args.precision == "tf32"):
        args.precision = "fp32"
    elif args.device == "cpu" and args.precision == "bf16" and args.modality != "image":
        args.precision = "fp32"
    if args.workers is None:
        args.workers = 4 if args.modality == "image" else 0
    options.update(seed=args.seed, precision=args.precision)
    cfg["eval"]["noise_seed"] = args.noise_seed
    cfg.update(dataset=args.dataset, protocol=args.protocol)
    args.run = args.output / args.dataset / (args.model or args.protocol)
    if args.category:
        args.run /= args.category
    args.run /= f"seed{args.seed}"
    if args.checkpoint:
        args.epoch = 0
    if args.epoch is None:
        selected = cfg["eval"].get("epoch", 0)
        args.epoch = selected if selected < options["epochs"] else 0
    args.snapshot = f"epoch{args.epoch}" if args.epoch else "final"
    if args.checkpoint:
        args.snapshot = args.checkpoint.stem
    return cfg


def evaluation_dir(args):
    if args.modality == "image":
        if args.task == "fps":
            return args.run
        metrics = "image" if args.image_only or args.dataset in IMAGE_ONLY else "full"
        name = "custom" if args.steps or args.solvers or args.tau else args.sweep
        return args.run / f"{name}_{metrics}_noise{args.noise_seed}"
    tag = f"{args.task}_{args.snapshot}"
    if args.entities:
        tag += "_subset"
    return args.run / tag


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train, evaluate or benchmark ODD across modalities."
    )
    parser.add_argument("task", choices=("prepare", "train", "eval", "fps"))
    parser.add_argument("--dataset", choices=DATASETS, default="mvtec_ad")
    parser.add_argument(
        "--config", type=Path, help="Override the YAML selected by --dataset"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("logs"))
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--precision", choices=("tf32", "bf16", "fp32"))
    parser.add_argument("--seed", type=int, help="Training seed and run directory")
    parser.add_argument(
        "--protocol", choices=("archive", "paper"), help="Table 2 training protocol"
    )
    training = parser.add_argument_group("training")
    training.add_argument("--resume", type=Path, help="Resume training from latest.pth")
    training.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Save inference weights every N epochs",
    )
    inference = parser.add_argument_group("evaluation and timing")
    checkpoint = inference.add_mutually_exclusive_group()
    checkpoint.add_argument("--checkpoint", type=Path, help="Inference weights")
    checkpoint.add_argument("--epoch", type=int, help="Saved epoch, or 0 for final.pth")
    inference.add_argument(
        "--sweep", default="odd", help="Named evaluation grid in the config"
    )
    inference.add_argument("--steps", type=int, nargs="+")
    inference.add_argument("--tau", type=float, nargs="+")
    inference.add_argument("--solvers", choices=NFE, nargs="+")
    inference.add_argument("--noise-seed", type=int)
    inference.add_argument(
        "--batch-size", type=int, help="Evaluation batch size or image FPS batch size"
    )
    inference.add_argument("--warmup", type=int, default=10)
    inference.add_argument("--iterations", type=int, default=50)
    image = parser.add_argument_group("images")
    image.add_argument("--model", help="Image preset, default dit_b")
    image.add_argument("--category", help="Train or evaluate a single category")
    image.add_argument("--meta-dir", type=Path, help="Real-IAD JSON directory")
    image.add_argument(
        "--backbone-weights", type=Path, help="Local EfficientNet-B4 or KL-16 weights"
    )
    image.add_argument("--image-only", action="store_true", help="Skip pixel metrics")
    image.add_argument("--save-maps", action="store_true", help="Save raw pixel errors")
    cloud = parser.add_argument_group("point clouds")
    cloud.add_argument(
        "--cache", type=Path, help="Point-MAE feature cache for one dataset"
    )
    cloud.add_argument(
        "--pointmae", type=Path, help="Point-MAE modelnet_8k.pth checkpoint"
    )
    parser.add_argument(
        "--entities", nargs="+", help="SMD machine names or three-digit UCR IDs"
    )
    args = parser.parse_args(argv)
    kind = DATASETS[args.dataset]
    if args.task == "prepare" and kind != "pointcloud":
        parser.error("Only point clouds require preparation")
    if args.task not in ("eval", "fps") and (
        args.checkpoint or args.epoch is not None or args.batch_size
    ):
        parser.error("--checkpoint, --epoch and --batch-size are inference options")
    if args.task != "train" and args.resume:
        parser.error("--resume requires train")
    if args.entities and kind != "timeseries":
        parser.error("--entities requires smd or ucr")
    if kind != "image" and any(
        (
            args.model,
            args.category,
            args.image_only,
            args.save_maps,
            args.meta_dir,
            args.backbone_weights,
        )
    ):
        parser.error("Image options require an image dataset")
    if args.category and args.category not in CLASSES[args.dataset]:
        parser.error(f"Expected a category in {CLASSES[args.dataset]}")
    if kind == "image" and args.protocol:
        parser.error("Use --model to select the image preset")
    args.protocol = args.protocol or ("archive" if kind != "image" else None)
    if args.batch_size is not None and (
        kind == "pointcloud" or (args.task == "fps" and kind != "image")
    ):
        parser.error("Point-cloud evaluation and Table 2 timing use batch size one")
    if int(os.environ.get("WORLD_SIZE", 1)) > 1 and (
        kind != "image" or args.task == "fps"
    ):
        parser.error("Use one process for Table 2 experiments and throughput")
    try:
        cfg = configuration(args)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    if (
        min(args.warmup, args.workers, args.save_every, args.epoch) < 0
        or args.iterations < 1
        or (args.batch_size is not None and args.batch_size < 1)
    ):
        parser.error(
            "Check batch size, iterations, warmup, workers and checkpoint intervals"
        )
    if args.sweep != "odd" and args.sweep not in cfg["eval"].get("sweeps", {}):
        parser.error(f"Unknown sweep {args.sweep} in {args.config}")
    if args.model == "optimal" and (
        args.task != "eval" or args.checkpoint or args.epoch
    ):
        parser.error(
            "The empirical velocity uses training images. Run eval without weights."
        )
    for solver, tau, steps in grid(args, cfg["eval"]):
        if steps < 1 or not 0 < tau <= 1 or solver not in NFE:
            parser.error("Use positive steps, tau in (0, 1] and a supported solver")
        if args.model == "optimal" and solver != "euler":
            parser.error("Use Euler for the empirical velocity experiment")
    return args, cfg
