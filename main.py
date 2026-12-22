"""Train or evaluate an ODD image model."""

import argparse
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

from src.backbone import EfficientNetB4
from src.data import CLASSES, IMAGE_ONLY, ImageDataset
from src.dit import DiT, load_weights
from src.evaluate import benchmark, evaluate
from src.flow import NFE
from src.optimal import PatchVelocity
from src.train import train
from src.utils import rank, read_checkpoint, setup, world_size


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["train", "eval", "fps"])
    parser.add_argument("--config", type=Path, default=Path("configs/odd.yaml"))
    parser.add_argument("--dataset", choices=CLASSES, default="mvtec_ad")
    parser.add_argument("--category", help="Train or evaluate a single-category model")
    parser.add_argument("--model", default="dit_b")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--meta-dir", type=Path, help="Real-IAD JSON directory")
    parser.add_argument("--output", type=Path, default=Path("logs"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cpu", "cuda"],
    )
    parser.add_argument("--precision", choices=["tf32", "bf16", "fp32"], default="tf32")
    parser.add_argument(
        "--backbone-weights", type=Path, help="Local EfficientNet-B4 weights"
    )
    parser.add_argument("--resume", type=Path, help="Resume training from latest.pth")
    parser.add_argument("--checkpoint", type=Path, help="Model weights for eval or fps")
    parser.add_argument(
        "--sweep", default="odd", help="Named evaluation grid in the config"
    )
    parser.add_argument("--steps", type=int, nargs="+")
    parser.add_argument("--tau", type=float, nargs="+")
    parser.add_argument("--solvers", choices=NFE, nargs="+")
    parser.add_argument("--noise-seed", type=int)
    parser.add_argument(
        "--image-only", action="store_true", help="Compute just the three image metrics"
    )
    parser.add_argument(
        "--save-maps", action="store_true", help="Save raw pixel errors as NumPy arrays"
    )
    parser.add_argument(
        "--batch-size", type=int, help="Evaluation or throughput batch size"
    )
    parser.add_argument("--warmup", type=int, default=10, help="FPS warmup batches")
    parser.add_argument("--iterations", type=int, default=50, help="FPS timed batches")
    args = parser.parse_args()
    if args.device == "cpu" and args.precision == "tf32":
        args.precision = "fp32"
    with args.config.open() as file:
        config = yaml.safe_load(file)
    config["train"].update(config.get("train_overrides", {}).get(args.model, {}))
    if args.model not in config["models"] or args.sweep not in config["eval"]["sweeps"]:
        parser.error(
            "Unknown model or sweep. See the selected YAML file for available presets."
        )
    if args.task == "train" and (args.checkpoint or args.batch_size):
        parser.error(
            "For training use --resume and set the global batch size in the YAML file"
        )
    if args.task != "train" and args.resume:
        parser.error("Use --checkpoint for inference")
    if args.category and args.category not in CLASSES[args.dataset]:
        parser.error(f"Expected a category in {CLASSES[args.dataset]}")
    if (
        args.workers < 0
        or args.iterations < 1
        or (args.batch_size is not None and args.batch_size < 1)
    ):
        parser.error("Check worker count, iterations and batch size")
    if args.noise_seed is None:
        args.noise_seed = config["eval"]["noise_seed"]
    sweep = config["eval"]["sweeps"][args.sweep]
    if any(k < 1 for k in args.steps or sweep["steps"]):
        parser.error("Each step count must be positive")
    if any(not 0 < t <= 1 for t in args.tau or sweep["tau"]):
        parser.error("Each perturbation must be in (0, 1]")
    if args.model == "optimal":
        if args.task != "eval" or args.checkpoint:
            parser.error(
                "The optimal velocity uses the training images directly. Run eval without --checkpoint."
            )
        if any(s != "euler" for s in args.solvers or sweep["solvers"]):
            parser.error("Use Euler for the empirical velocity experiment")
        args.precision = "fp32"
    args.run = args.output / args.dataset / args.model
    if args.category:
        args.run /= args.category
    args.run /= f"seed{args.seed}"
    return args, config


def run(args, config, device):
    architecture = config["models"][args.model]
    classes = [args.category] if args.category else CLASSES[args.dataset]
    if args.task == "fps" and world_size() > 1:
        raise ValueError("Measure FPS on one device")
    if args.task != "train" and args.model != "optimal" and args.checkpoint is None:
        args.checkpoint = args.run / "final.pth"
    if args.checkpoint and not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Train the model first or pass --checkpoint. Missing {args.checkpoint}"
        )

    dataset_args = dict(
        name=args.dataset,
        data_dir=args.data_dir,
        category=args.category,
        meta_dir=args.meta_dir,
        image_only=args.image_only,
    )
    if args.task == "train" or args.model == "optimal":
        training = ImageDataset(split="train", **dataset_args)
    monitor = args.task == "train" and config["train"]["eval_every"]
    if args.task == "eval" or monitor:
        test = ImageDataset(split="test", **dataset_args)
    backbone = EfficientNetB4(architecture["resolution"], args.backbone_weights).to(
        device
    )
    if args.model == "optimal":
        batch = args.batch_size or config["eval"]["batch_size"]
        model = PatchVelocity.from_dataset(
            backbone, training, device, args.workers, batch
        )
    else:
        model = DiT(len(classes), **architecture)
        if args.checkpoint:
            load_weights(model, read_checkpoint(args.checkpoint, classes, architecture))
        model.to(device)
    output = args.run
    if args.task == "eval":
        metric_set = (
            "image" if args.image_only or args.dataset in IMAGE_ONLY else "full"
        )
        grid = "custom" if args.steps or args.solvers or args.tau else args.sweep
        output /= f"{grid}_{metric_set}_noise{args.noise_seed}"
    if rank() == 0:
        output.mkdir(parents=True, exist_ok=True)
        info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        info.update(world_size=world_size(), torch_version=str(torch.__version__))
        with (output / f"{args.task}.yaml").open("w") as file:
            yaml.safe_dump({"arguments": info, "config": config}, file, sort_keys=False)
        print(
            f"{args.task} {args.model} on {args.dataset} ({device}, categories={len(classes)})",
            flush=True,
        )
    if args.task == "train":

        def check(epoch):
            evaluate(
                model,
                backbone,
                test,
                args,
                config["eval"],
                device,
                output / f"epoch{epoch}",
            )

        train(
            model, backbone, training, args, config, device, check if monitor else None
        )
    elif args.task == "eval":
        evaluate(model, backbone, test, args, config["eval"], device, output)
    else:
        benchmark(model, backbone, args, device, output)


if __name__ == "__main__":
    args, config = parse_args()
    device = setup(args.device, args.seed, args.precision)
    try:
        run(args, config, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
