"""Run ODD on images, skeletons, point clouds or time series."""

from collections import defaultdict

import torch.distributed as dist

from src.config import evaluation_dir, parse_args
from src.core.evaluate import benchmark, evaluate
from src.core.train import train
from src.modalities import MODALITIES
from src.utils.checkpoint import inference_path, restore
from src.utils.distributed import rank, setup
from src.utils.logging import write_settings


def run(args, config):
    adapter = MODALITIES[args.modality]
    jobs = adapter.jobs(args.dataset, args.entities)
    if args.task == "fps":
        jobs = jobs[:1]
    if len(jobs) > 1 and (args.checkpoint or args.resume):
        raise ValueError("Specify one entity when using a single checkpoint")
    results = defaultdict(list)
    output = evaluation_dir(args)
    for subdir, entities in jobs:
        device = setup(args.device, args.seed, args.precision)
        modality = adapter(args, config, device, args.run / subdir, entities)
        if args.task == "prepare":
            modality.prepare()
            return
        checkpoint = None
        if args.task in ("eval", "fps") and modality.requires_checkpoint:
            checkpoint = inference_path(modality.run, args)
        model = modality.build_model()
        if checkpoint is not None:
            restore(model, modality, checkpoint)
        model.to(device)
        if args.task == "train":
            train(model, modality)
        elif args.task == "eval":
            data = modality.build_dataset("test")
            evaluate(model, modality, data, output, results)
        else:
            benchmark(model, modality, results)
    if rank() == 0 and results:
        write_settings(output / f"{args.task}.yaml", args, config)
        modality.report(output, results)


def main(argv=None):
    args, config = parse_args(argv)
    try:
        run(args, config)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
