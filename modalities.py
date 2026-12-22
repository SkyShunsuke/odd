"""Train or evaluate ODD on the six Table 2 datasets."""

import argparse
import itertools
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src import pointcloud, pose, timeseries
from src.flow import reconstruct
from src.tokens import TokenDiT, fit
from src.utils import setup, write_csv


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("prepare", "train", "eval", "fps"))
    parser.add_argument(
        "--dataset",
        required=True,
        choices=("hr_stc", "hr_ubn", "real3d_ad", "anomalyshape", "smd", "ucr"),
    )
    parser.add_argument("--config", type=Path, default=Path("configs/modalities.yaml"))
    parser.add_argument("--protocol", choices=("archive", "paper"), default="archive")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--cache", type=Path, help="Point-MAE feature cache for this dataset"
    )
    parser.add_argument(
        "--pointmae", type=Path, help="Point-MAE modelnet_8k.pth checkpoint"
    )
    parser.add_argument("--output", type=Path, default=Path("logs"))
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, help="Training seed and run directory")
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Save intermediate inference weights every N epochs",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        help="Evaluate a saved epoch, or use 0 for final.pth",
    )
    parser.add_argument(
        "--entities", nargs="+", help="SMD machine names or three-digit UCR IDs"
    )
    parser.add_argument("--steps", type=int, nargs="+", default=[1])
    parser.add_argument("--tau", type=float, nargs="+")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args(argv)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        parser.error(
            "Run one process per experiment. UCR series can run independently via --entities."
        )
    if (
        args.iterations < 1
        or args.warmup < 0
        or args.workers < 0
        or args.save_every < 0
    ):
        parser.error(
            "Expected positive iterations and nonnegative warmup, workers and save interval"
        )
    if args.epoch is not None and args.task not in ("eval", "fps"):
        parser.error("--epoch selects weights for eval or fps")
    return args


def configuration(args):
    sections = yaml.safe_load(args.config.read_text())
    kind, base = next(
        (k, v) for k, v in sections.items() if args.dataset in v["datasets"]
    )
    dataset = base["datasets"][args.dataset]
    cfg = {k: v for k, v in base.items() if k != "datasets"}
    for override in [
        dataset,
        dataset.get("paper", {}) if args.protocol == "paper" else {},
    ]:
        for key, value in override.items():
            if key in ("model", "train", "eval", "flow"):
                cfg[key] = {**cfg.get(key, {}), **value}
            elif key != "paper":
                cfg[key] = value
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    if args.device == "cpu":
        cfg["train"]["precision"] = "fp32"
    cfg.update(dataset=args.dataset, protocol=args.protocol)
    return kind, cfg


def jobs(dataset, entities):
    """UCR trains independently per sequence. SMD shares one conditional model."""
    if dataset not in ("smd", "ucr"):
        if entities:
            raise ValueError("--entities is only supported by smd and ucr")
        return [("", [])]
    available = (
        timeseries.MACHINES if dataset == "smd" else [f"{i:03d}" for i in range(1, 251)]
    )
    names = entities or available
    if len(set(names)) != len(names) or set(names) - set(available):
        raise ValueError(
            f"Expected unique {dataset} entities from {available[0]} to {available[-1]}"
        )
    return [("", names)] if dataset == "smd" else [(name, [name]) for name in names]


@torch.inference_mode()
def throughput(model, kind, cfg, cache, weights, device, args, steps, tau):
    """Time a single device-resident window or registered point cloud per iteration."""
    options = cfg["eval"]
    gen = torch.Generator(device=device).manual_seed(options["seed"])
    if kind == "cloud":
        paths = [
            cache / "reg" / f"{pointcloud.key(r)}.npy"
            for r in pointcloud.records(cfg, "test")
        ]
        path = sorted(paths, key=lambda p: p.stat().st_size)[len(paths) // 2]
        points = torch.from_numpy(np.load(path)).to(device)
        backbone = pointcloud.extractor(cfg, weights, device)
        mean, std = pointcloud.stats(cache, device)

        def score():
            tokens, centers, nearest = pointcloud.extract(backbone, points)
            x = (tokens - mean) / std
            return pointcloud.point_scores(
                model, x[None], centers[None], nearest, options, gen, steps, tau
            ).max()
    else:
        x = torch.randn(
            1,
            cfg["model"]["length"],
            cfg["model"]["channels"],
            device=device,
            generator=gen,
        )
        labels = torch.zeros(1, dtype=torch.long, device=device)
        noise = torch.randn_like(x)

        def score():
            if kind == "pose":
                return pose.draw_scores(model, x, options, gen, steps, tau)[
                    options["aggregation"]
                ]
            pred = reconstruct(model, x, labels, noise, tau, steps)
            return (pred - x).square().sum(-1)

    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=cfg["train"]["precision"] == "bf16"
    ):
        for _ in range(args.warmup):
            score()
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.iterations):
            score()
        if device.type == "cuda":
            torch.cuda.synchronize()
    return args.iterations / (time.perf_counter() - start)


def report(folder, results):
    summary = []
    for (steps, tau), rows in results.items():
        metrics = {
            k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "entity"
        }
        write_csv(
            folder / f"tau{tau:g}_k{steps}.csv",
            rows + [dict(entity="average", **metrics)],
        )
        summary.append(dict(steps=steps, tau=tau, entities=len(rows), **metrics))
        print(folder, summary[-1], flush=True)
    write_csv(folder / "summary.csv", summary)


def main(argv=None):
    args = parse_args(argv)
    kind, cfg = configuration(args)
    seed = cfg["train"]["seed"]
    root = args.data_dir / cfg["root"]
    cache = args.cache or args.data_dir / "mc3dad_cache" / (
        "shapenet_regbest" if args.dataset == "anomalyshape" else args.dataset
    )
    weights = args.pointmae or args.data_dir / "pretrain_ckp/modelnet_8k.pth"
    folder = args.output / args.dataset / args.protocol / f"seed{seed}"
    runs = jobs(args.dataset, args.entities)
    if args.task == "prepare":
        if kind != "cloud":
            raise ValueError("Only point clouds require a separate preparation step")
        device = setup(args.device, seed, cfg["train"]["precision"])
        pointcloud.prepare(root, cfg, cache, weights, device)
        return
    if args.task == "fps" and len(runs) > 1:
        runs = runs[:1]
    grid = itertools.product(args.steps, args.tau or [cfg["eval"]["tau"]])
    results = {pair: [] for pair in grid}
    epoch = args.epoch
    if epoch is None:
        selected = cfg["eval"].get("epoch", 0)
        epoch = selected if selected < cfg["train"]["epochs"] else 0
    if epoch < 0:
        raise ValueError("Epoch must be nonnegative")
    snapshot = f"epoch{epoch}" if epoch else "final"
    for subdir, names in runs:
        run = folder / subdir
        device = setup(args.device, seed, cfg["train"]["precision"])
        model = TokenDiT(kind, **cfg["model"]).to(device)
        if args.task == "train":
            run.mkdir(exist_ok=True, parents=True)
            if kind == "series":
                data = timeseries.train_data(root, cfg, names)
            elif kind == "pose":
                data = pose.Trajectories(root, cfg, True, run)
            else:
                data = pointcloud.train_data(cache, cfg)
            fit(
                model,
                data,
                {**cfg, "entities": names},
                device,
                run,
                args.workers,
                args.save_every,
            )
            continue
        path = run / f"{snapshot}.pth"
        if epoch and not path.is_file() and (run / "final.pth").is_file():
            saved = yaml.safe_load((run / "train.yaml").read_text())
            if saved["train"]["epochs"] == epoch:
                path = run / "final.pth"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if kind == "series" and not set(names).issubset(state["config"]["entities"]):
            raise ValueError(f"Requested entities absent from training split in {run}")
        if state["config"]["model"] != cfg["model"]:
            raise ValueError(f"Model configuration differs from checkpoint in {run}")
        model.load_state_dict(state["model"])
        model.eval()
        if kind == "pose" and args.task == "eval":
            data = pose.Trajectories(root, cfg, False, run)
        for (steps, tau), rows in results.items():
            if args.task == "fps":
                fps = throughput(
                    model, kind, cfg, cache, weights, device, args, steps, tau
                )
                rows.append(dict(entity=subdir or args.dataset, fps=fps))
            elif kind == "series":
                rows.extend(
                    timeseries.evaluate(model, root, cfg, names, device, steps, tau)
                )
            elif kind == "pose":
                rows.extend(pose.evaluate(model, cfg, data, device, steps, tau))
            else:
                rows.extend(pointcloud.evaluate(model, cache, cfg, device, steps, tau))
    if args.task in ("eval", "fps"):
        tag = f"{args.task}_{snapshot}"
        if args.entities:
            tag += "_subset"
        report(folder / tag, results)
        settings = dict(
            dataset=args.dataset,
            protocol=args.protocol,
            snapshot=snapshot,
            seed=seed,
            steps=args.steps,
            tau=args.tau or [cfg["eval"]["tau"]],
            entities=args.entities,
            device=str(device),
            precision=cfg["train"]["precision"],
            evaluation=cfg["eval"],
        )
        if args.task == "fps":
            settings.update(iterations=args.iterations, warmup=args.warmup)
        (folder / tag / "settings.yaml").write_text(
            yaml.safe_dump(settings, sort_keys=False)
        )


if __name__ == "__main__":
    main()
