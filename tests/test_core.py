"""Regression checks for the shared trainer and reconstruction loop."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

import main
from src.core.evaluate import Scorer, grid
from src.modalities import MODALITIES
from src.modalities.base import Batch


def setUpModule():
    torch.set_num_threads(2)


def adapter(dataset, *options):
    args, cfg = main.parse_args(
        ["eval", "--device", "cpu", "--dataset", dataset, *options]
    )
    return MODALITIES[args.modality](args, cfg, torch.device("cpu"), args.run, [])


class Reconstruction(unittest.TestCase):
    def test_grid(self):
        options = "--steps 1 2 1 --tau 0.3 0.5 --solvers euler heun".split()
        for dataset in ("mpdd", "smd", "hr_stc", "real3d_ad"):
            with self.subTest(dataset=dataset):
                modality = adapter(dataset, *options)
                points = grid(modality.args, modality.options)
                self.assertEqual(len(points), 8)
                self.assertEqual(points[0], ("euler", 0.3, 1))
                self.assertEqual(points[-1], ("heun", 0.5, 2))

    def test_noise_across_batches(self):
        def zero_velocity(x, t, condition):
            return torch.zeros_like(x)

        batch = Batch(torch.zeros(3, 119, 2))
        series = Scorer(zero_velocity, adapter("smd"), "euler", 0.2, 1)
        scores = series(batch)
        self.assertTrue(torch.equal(scores[0], scores[1]))
        self.assertTrue(torch.equal(scores[:1], series(Batch(batch.x[:1]))))

        video = Scorer(zero_velocity, adapter("hr_stc"), "euler", 0.5, 1)
        first = video(batch)["mean"]
        self.assertFalse(torch.equal(first, video(batch)["mean"]))
        repeat = Scorer(zero_velocity, adapter("hr_stc"), "euler", 0.5, 1)
        self.assertTrue(torch.equal(first, repeat(batch)["mean"]))

    def test_aggregation_order(self):
        x = torch.zeros(1, 119, 2)
        draws = [torch.ones_like(x), -torch.ones_like(x)]
        video = adapter("hr_stc")
        errors = video.anomaly_score(x, iter(draws), None)
        self.assertEqual(errors["mean"].item(), 0.5)
        self.assertEqual(errors["best"].item(), 0.5)

        cloud = adapter("real3d_ad")
        cloud.options.update(draws=2, smoothing=1)
        points = cloud.anomaly_score(x, iter(draws), (torch.arange(119), None, None))
        self.assertTrue(torch.equal(points, torch.zeros(119)))


class Checkpoints(unittest.TestCase):
    def test_missing_checkpoint_precedes_backbone_download(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch("src.modalities.image.EfficientNetB4") as backbone,
        ):
            with self.assertRaisesRegex(FileNotFoundError, "final.pth"):
                main.main(["eval", "--device", "cpu", "--output", root])
            backbone.assert_not_called()

    def test_resume_with_uneven_microbatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "smd/train"
            data.mkdir(parents=True)
            values = np.random.default_rng(0).random((200, 38))
            np.savetxt(data / "machine-1-1.txt", values, delimiter=",")
            cfg = yaml.safe_load(Path("configs/timeseries.yaml").read_text())
            cfg["model"].update(width=16, heads=2, depth=1)
            cfg["train"].update(
                epochs=3, warmup_epochs=0, batch_size=4, micro_batch=3, save_every=2
            )
            config = root / "tiny.yaml"
            config.write_text(yaml.safe_dump(cfg))
            args = [
                "train",
                "--dataset",
                "smd",
                "--entities",
                "machine-1-1",
                "--device",
                "cpu",
                "--config",
                str(config),
                "--save-every",
                "1",
                "--data-dir",
                tmp,
                "--output",
                tmp,
            ]
            main.main(args)
            run = root / "smd/archive/seed0"
            self.assertTrue((run / "epoch1.pth").is_file())
            history = (run / "train.csv").read_text()
            expected = torch.load(run / "final.pth", weights_only=True)["model"]
            main.main([*args, "--resume", str(run / "latest.pth")])
            resumed = torch.load(run / "final.pth", weights_only=True)["model"]
            self.assertEqual((run / "train.csv").read_text(), history)
            torch.testing.assert_close(resumed, expected, rtol=0, atol=0)
