"""Offline tests for the equations, metrics, data splits and training pipeline."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import average_precision_score

import main
from src.core.evaluate import Scorer
from src.core.flow import NFE, flow_loss, reconstruct
from src.core.train import learning_rate
from src.datasets.image import CLASSES, ImageDataset
from src.metrics.image import image_scores, pixel_ap, pixel_metrics
from src.modalities.image import Image as ImageTask
from src.modalities.latent import CachedImage
from src.models.dit import DiT, load_weights
from src.models.efficientnet import EfficientNetB4
from src.models.optimal import PatchVelocity
from src.models.vae import KL16


def setUpModule():
    torch.set_num_threads(2)
    torch.manual_seed(0)


class Equations(unittest.TestCase):
    def test_flowad_weights(self):
        model = DiT(classes=2, depth=1, width=32, heads=2, resolution=8)
        state = {f"module.model.{k}": v for k, v in model.state_dict().items()}
        state["module.model.y_embedder.embedding_table.weight"] = state.pop(
            "module.model.labels.weight"
        )
        state["module.model.v_embedder.embedding_table.weight"] = torch.zeros(5, 32)
        state["module.solver.velocity_model.pos_embed"] = model.pos_embed
        load_weights(model, {"model": state})

    def test_patch_velocity(self):
        refs = torch.randn(11, 3)
        x = torch.randn(2, 3, 2, 2)
        t = torch.tensor([0.3, 0.3])
        query = x.permute(0, 2, 3, 1).reshape(-1, 3)
        distances = (query[:, None] - 0.3 * refs).square().sum(-1)
        mean = torch.softmax(-distances / (2 * 0.7**2), dim=1) @ refs
        velocity = PatchVelocity(refs, chunk_size=3)(x, t, None)
        torch.testing.assert_close(
            velocity.permute(0, 2, 3, 1).reshape(-1, 3), (mean - query) / 0.7
        )

    def test_velocity_and_step_count(self):
        clean = torch.randn(2, 3, 4, 4)
        noise = torch.randn(1, 3, 4, 4)
        labels = torch.tensor([0, 1])
        calls = []

        def exact(x, t, y):
            calls.append(t)
            self.assertTrue(torch.equal(y, labels))
            return clean - noise

        for method, nfe in NFE.items():
            for k in (1, 4):
                calls.clear()
                result = reconstruct(exact, clean, labels, noise, 0.9, k, method)
                torch.testing.assert_close(calls[0], torch.tensor([0.1, 0.1]))
                self.assertEqual(len(calls), k * nfe)
                torch.testing.assert_close(result, clean)
        with patch("torch.randn_like", return_value=noise.expand_as(clean)):
            for schedule in ("uniform", "logistic"):
                self.assertEqual(flow_loss(exact, clean, labels, schedule).item(), 0)

    def test_dit_initialization(self):
        model = DiT(classes=2, depth=1, width=32, heads=2, resolution=8)
        x = torch.randn(2, 272, 8, 8)
        out = model(x, torch.rand(2), torch.arange(2))
        torch.testing.assert_close(out, torch.zeros_like(x))
        flow_loss(model, x, torch.arange(2)).backward()
        self.assertGreater(model.output.weight.grad.abs().sum(), 0)

    def test_vae_and_dit_s_shapes(self):
        _, cfg = main.parse_args(["train", "--model", "dit_s_vae", "--device", "cpu"])
        # Check the full architecture without allocating weights or downloading them.
        with torch.device("meta"):
            vae = KL16()
            model = DiT(classes=1, **cfg["model"])
            rgb = torch.empty(1, 3, 256, 256)
            z = vae.encode(rgb)
            self.assertEqual(z.shape, (1, 16, 16, 16))
            velocity = model(z, torch.zeros(1), torch.zeros(1, dtype=torch.long))
            self.assertEqual(velocity.shape, z.shape)
            self.assertEqual(vae.decode(z).shape, rgb.shape)

    def test_schedule(self):
        config = yaml.safe_load(Path("configs/image.yaml").read_text())["train"]
        self.assertAlmostEqual(learning_rate(0, 1, config), 1e-6)
        self.assertAlmostEqual(learning_rate(40, 1, config), 5e-5)
        self.assertAlmostEqual(learning_rate(300, 1, config), 5e-6)


class Metrics(unittest.TestCase):
    def test_ties_and_regions(self):
        masks = np.zeros((2, 5, 5), bool)
        masks[0, 0, 0] = True
        masks[0, 3:, 3:] = True
        perfect = masks.astype(np.float32)
        for value in pixel_metrics(masks, perfect).values():
            self.assertAlmostEqual(value, 1)
        scores = (
            np.random.default_rng(10).integers(0, 4, masks.shape).astype(np.float32)
        )
        self.assertAlmostEqual(
            pixel_ap(masks, scores, chunk=6),
            average_precision_score(masks.ravel(), scores.ravel()),
        )
        # One small region above all negatives and a larger one below them.
        scores.fill(0.5)
        scores[masks] = 0
        scores[0, 0, 0] = 1
        self.assertAlmostEqual(pixel_metrics(masks, scores)["px_aupro"], 0.5)

    def test_constant_statistics(self):
        scores = image_scores(np.ones(3), np.array([0, 1, 2]))
        np.testing.assert_allclose(scores, [0, 0.5, 1])


class DataAndPipeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_metadata(self):
        root = self.root / "realiad_meta/realiad_jsons"
        root.mkdir(parents=True)
        for name in CLASSES["realiad"]:
            records = [
                {"image_path": "n.jpg", "anomaly_class": "OK", "mask_path": None},
                {"image_path": "a.jpg", "anomaly_class": "NG", "mask_path": "a.png"},
            ]
            (root / f"{name}.json").write_text(
                json.dumps({"train": records, "test": records})
            )
        train = ImageDataset("realiad", self.root, "train")
        self.assertEqual([s.category for s in train.samples], list(range(30)))
        test = ImageDataset("realiad", self.root, "test", category="tape")
        self.assertEqual([s.category for s in test.samples], [0, 0])
        self.assertTrue(test.samples[1].anomaly)
        split = self.root / "visa/split_csv"
        split.mkdir(parents=True)
        (split / "1cls.csv").write_text(
            "object,split,label,image,mask\ncandle,train,normal,a.jpg,\n"
            "candle,train,anomaly,b.jpg,b.png\ncandle,test,anomaly,c.jpg,c.png\n"
        )
        train = ImageDataset("visa", self.root, "train", category="candle")
        self.assertEqual(len(train), 1)
        test = ImageDataset("visa", self.root, "test", category="candle")
        self.assertEqual(test.samples[0].masks[0].name, "c.png")

    def test_nested_bmad(self):
        root = self.root / "bmad/BraTS2021_slice/test"
        for directory in ("good/img", "Ungood/img", "Ungood/label"):
            (root / directory).mkdir(parents=True)
            Image.new("L", (8, 8), 255).save(root / directory / "0.png")
        dataset = ImageDataset("brats", self.root, "test")
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.samples[1].masks, (root / "Ungood/label/0.png",))
        self.assertTrue(dataset[1]["mask"].all())

    def make_bottle(self):
        root = self.root / "mvtec_ad/bottle"
        for i, path in enumerate(
            [
                "train/good/0.png",
                "train/good/1.png",
                "test/good/0.png",
                "test/broken/0.png",
                "ground_truth/broken/0_mask.png",
            ]
        ):
            image = root / path
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", (16, 12), 50 * i).save(image)

    @torch.no_grad()
    def test_cached_and_online_latents(self):
        class Encoder(torch.nn.Module):
            def encode(self, rgb):
                pooled = torch.nn.functional.avg_pool2d(rgb.mean(1, keepdim=True), 16)
                return pooled.repeat(1, 16, 1, 1)

        self.make_bottle()
        args, cfg = main.parse_args(
            [
                "eval",
                "--model",
                "dit_s_vae",
                "--category",
                "bottle",
                "--data-dir",
                str(self.root),
                "--device",
                "cpu",
                "--workers",
                "0",
            ]
        )
        cfg["model"].update(depth=1, width=32, heads=2)
        device = torch.device("cpu")
        online = ImageTask(args, cfg, device, args.run, [])
        cached = CachedImage(args, cfg, device, args.run, [])
        encoder = Encoder()
        with patch("src.modalities.image.load_vae", return_value=encoder):
            model = online.build_model().eval()
        detector = cached.build_model().eval()
        detector.load_state_dict(model.state_dict())
        train_z = cached.cache(encoder, "train", 2)
        torch.testing.assert_close(train_z[:, 0, 0, 0], torch.tensor([0.0, 50 / 255]))
        cached.cache(encoder, "test", 2, limit=1)
        batch = next(online.batches(online.build_dataset("test")))
        preview = next(cached.batches(cached.build_dataset("test")))
        self.assertEqual(preview.metadata["anomaly"].tolist(), [False, True])
        for k in (1, 3):
            expected = Scorer(model, online, "euler", 0.9, k)(batch)
            actual = Scorer(detector, cached, "euler", 0.9, k)(preview)
            torch.testing.assert_close(actual, expected)

    def test_train_resume_and_evaluate(self):
        self.make_bottle()
        with patch(
            "sys.argv",
            [
                "main.py",
                "train",
                "--category",
                "bottle",
                "--device",
                "cpu",
                "--workers",
                "0",
                "--data-dir",
                str(self.root),
                "--output",
                str(self.root / "runs"),
            ],
        ):
            args, config = main.parse_args()
        config["train"].update(
            epochs=2, batch_size=2, micro_batch=1, warmup_epochs=1, save_every=1
        )
        config["model"] = dict(depth=1, width=32, heads=2, resolution=8, patch=2)
        args.save_maps = True
        backbone = EfficientNetB4(resolution=8, pretrained=False)
        with patch("src.modalities.image.EfficientNetB4", return_value=backbone):
            main.run(args, config)
            self.assertTrue((args.run / "final.pth").exists())
            args.resume = args.run / "latest.pth"
            config["train"]["epochs"] = 3
            main.run(args, config)
            self.assertEqual(
                torch.load(args.run / "final.pth", weights_only=True)["epoch"], 3
            )
            args.resume = None
            args.task = "eval"
            args.steps = [1, 2]
            main.run(args, config)
            result = args.run / "custom_full_noise0"
            with (result / "summary.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["nfe"] for row in rows], ["1", "2"])
            self.assertTrue(np.isfinite(float(rows[0]["mad"])))
            self.assertEqual(len(list(result.rglob("*.npy"))), 4)
