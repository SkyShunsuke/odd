"""Small local Table 2 runs. Only raw cloud registration needs Open3D."""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

import main
from src.datasets import pointcloud, timeseries
from src.metrics.timeseries import vus_roc
from src.modalities.timeseries import TimeSeries
from src.models.pointmae import PointTransformer


def setUpModule():
    torch.set_num_threads(2)
    torch.manual_seed(0)


class Protocols(unittest.TestCase):
    def test_jobs(self):
        self.assertEqual(len(TimeSeries.jobs("ucr", None)), 250)
        self.assertEqual(len(TimeSeries.jobs("smd", None)[0][1]), 28)
        with self.assertRaises(ValueError):
            TimeSeries.jobs("ucr", ["001", "001"])
        for name, stride, epochs in [("hr_stc", 6, 100), ("ucr", 10, 100)]:
            _, cfg = main.parse_args(
                ["train", "--dataset", name, "--protocol", "paper"]
            )
            self.assertEqual(cfg["stride"], stride)
            self.assertEqual(cfg["train"]["epochs"], epochs)

    def test_vus(self):
        rng = np.random.default_rng(0)
        labels = (rng.random(99) > 0.9).astype(int)
        scores = rng.integers(0, 20, 99).astype(float)
        # Reference VUS implementation with ties and overlapping buffers.
        self.assertAlmostEqual(vus_roc(labels, scores), 0.956155652793489, places=12)

    def test_cloud_splits(self):
        for split, ntrain, ntest, classes in [
            ("real3d", 48, 1206, 12),
            ("shapenet", 160, 1312, 40),
        ]:
            train, test = [
                pointcloud.records(dict(split=split), s) for s in ["train", "test"]
            ]
            self.assertEqual((len(train), len(test)), (ntrain, ntest))
            self.assertEqual(len(set(r["clsname"] for r in train)), classes)
            self.assertFalse(any(r["label"] for r in train))
            self.assertEqual(
                len({pointcloud.key(r) for r in train + test}), ntrain + ntest
            )

    def test_registration_selection(self):
        points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 2, 0]])
        centered = points - points.mean(0)
        with patch(
            "src.datasets.pointcloud.register", return_value=points + 10
        ) as register:
            np.testing.assert_allclose(pointcloud.align(points, points, 4), centered)
            self.assertEqual(register.call_count, 4)
        with patch(
            "src.datasets.pointcloud.register", return_value=centered
        ) as register:
            np.testing.assert_allclose(
                pointcloud.align(2 * points, points, 4), centered
            )

    def test_extractor(self):
        model = PointTransformer(group_size=3, num_group=4).eval()
        tokens, centers, nearest = pointcloud.extract(model, torch.randn(16, 3))
        self.assertEqual(tokens.shape, (4, 384))
        self.assertEqual(centers.shape, (4, 3))
        self.assertEqual(nearest.shape, (16,))
        torch.testing.assert_close(tokens.mean(1), torch.zeros(4), atol=1e-6, rtol=0)


class Runs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = {
            k: yaml.safe_load(Path(f"configs/{k}.yaml").read_text())
            for k in ("pointcloud", "timeseries", "video")
        }
        self.rng = np.random.default_rng(42)

    def run_case(self, kind, name, entities=None, prepare=False):
        section = self.config[kind]
        dataset = section["datasets"][name]
        dataset.setdefault("model", {}).update(width=16, heads=2, depth=1)
        dataset.setdefault("train", {}).update(
            batch_size=4, micro_batch=2, epochs=1, warmup_epochs=0, min_updates=0
        )
        dataset["eval"].update(batch_size=16)
        if kind == "pointcloud":
            dataset["train"].update(batch_size=1)
            dataset["eval"].update(smoothing=3)
            dataset.update(split_dir=str(self.root), groups=4, neighbors=3)
        config = self.root / "config.yaml"
        config.write_text(yaml.safe_dump(section))
        args = [
            "--config",
            str(config),
            "--dataset",
            name,
            "--device",
            "cpu",
            "--data-dir",
            str(self.root),
            "--output",
            str(self.root / "logs"),
            "--seed",
            "0",
        ]
        if kind == "pointcloud":
            args += ["--cache", str(self.root / "cache" / name)]
        if entities:
            args += ["--entities", *entities]
        if prepare:
            main.main(["prepare", *args])
        main.main(["train", *args])
        main.main(["eval", *args, "--steps", "1", "2"])
        folder = self.root / "logs" / name / "archive/seed0"
        tag = "eval_final_subset" if entities else "eval_final"
        with (folder / tag / "summary.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([int(r["steps"]) for r in rows], [1, 2])
        metric = dict(
            timeseries="vus_roc", video="frame_auroc", pointcloud="object_auroc"
        )[kind]
        for row in rows:
            self.assertTrue(0 <= float(row[metric]) <= 1)
        if kind != "pointcloud" or prepare:
            main.main(["fps", *args, "--warmup", "0", "--iterations", "1"])

    def test_ucr(self):
        root = self.root / "ucr_anomaly/AnomalyArchive"
        root.mkdir(parents=True)
        for name in ["001", "002"]:
            np.savetxt(
                root / f"{name}_UCR_Anomaly_example_300_360_379.txt",
                self.rng.normal(size=621),
            )
        self.run_case("timeseries", "ucr", ["001", "002"])
        values, labels, _ = timeseries.load_series(root, "001", False)
        self.assertEqual(values[0].item(), -1)
        self.assertEqual(np.flatnonzero(labels).tolist(), list(range(61, 80)))

    def test_smd(self):
        for split in ["train", "test", "test_label"]:
            root = self.root / "smd" / split
            root.mkdir(parents=True)
            values = self.rng.uniform(size=(303, 38))
            if split == "test_label":
                values = np.zeros(303)
                values[80:123] = 1
            np.savetxt(root / "machine-1-1.txt", values, delimiter=",")
        self.run_case("timeseries", "smd", ["machine-1-1"])

    def test_pose(self):
        for name, cfg in self.config["video"]["datasets"].items():
            root = self.root / cfg["root"]
            for split in ["training", "testing"]:
                folder = root / split / "trajectories/01_001"
                folder.mkdir(parents=True)
                data = np.c_[np.arange(1, 51), self.rng.uniform(0, 200, size=(50, 34))]
                np.savetxt(folder / "1.csv", data, delimiter=",")
            masks = root / "testing/test_frame_mask"
            masks.mkdir()
            np.save(masks / "01_001.npy", np.arange(50) > 30)
            if "hr_masks" in cfg:
                folder = root / cfg["hr_masks"]
                folder.mkdir(parents=True)
                np.save(folder / "01_001.npy", np.arange(50) != 3)
            self.run_case("video", name)

    def cloud_files(self, split):
        for phase in ("train", "test"):
            rows = [
                dict(
                    filename=f"plane/{phase}/{i}.pcd",
                    clsname="plane",
                    label=int(phase == "test" and i == 1),
                )
                for i in range(2)
            ]
            if phase == "test":
                rows[1]["maskname"] = "plane/GT/1.txt"
            (self.root / f"{split}_{phase}.json").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            yield from rows

    def test_cached_clouds(self):
        for name in ["real3d_ad", "anomalyshape"]:
            folder = self.root / "cache" / name / "feat"
            folder.mkdir(parents=True)
            np.savez(
                folder.parent / "norm_stats.npz",
                mean=np.zeros(384, np.float32),
                std=np.ones(384, np.float32),
            )
            for record in self.cloud_files(
                self.config["pointcloud"]["datasets"][name]["split"]
            ):
                np.savez(
                    folder / f"{pointcloud.key(record)}.npz",
                    tokens=self.rng.normal(size=(4, 384)).astype(np.float32),
                    center=self.rng.normal(size=(4, 3)).astype(np.float32),
                    nn_map=np.arange(20) % 4,
                    mask=(np.arange(20) > 10) * record["label"],
                )
            self.run_case("pointcloud", name)

    @unittest.skipUnless(
        importlib.util.find_spec("open3d"), "optional Open3D dependency"
    )
    def test_raw_clouds(self):
        import open3d as o3d

        weights = self.root / "pretrain_ckp/modelnet_8k.pth"
        weights.parent.mkdir()
        state = PointTransformer().state_dict()
        torch.save(
            {"base_model": {"module.MAE_encoder." + k: v for k, v in state.items()}},
            weights,
        )
        for record in self.cloud_files("real3d"):
            points = self.rng.normal(size=(256, 3))
            path = self.root / "real3d_ad" / record.get("maskname", record["filename"])
            path.parent.mkdir(exist_ok=True, parents=True)
            if record["label"]:
                np.savetxt(path, np.c_[points, np.arange(256) > 140], delimiter=",")
            else:
                cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
                o3d.io.write_point_cloud(str(path), cloud)
        self.run_case("pointcloud", "real3d_ad", prepare=True)
