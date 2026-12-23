"""Offline dataset installer tests using small releases with real split layouts."""

import hashlib
import io
import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.datasets import download, install
from src.datasets.image import CLASSES, ImageDataset
from src.modalities import DATASETS


class DatasetInstall(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.data = self.base / "data"

    def run_cli(self, *args):
        install.main(["--data-dir", str(self.data), *map(str, args)])

    def test_selection(self):
        self.assertEqual(set(install.SOURCES), set(DATASETS) | {"pointmae"})
        self.assertEqual(install.select(["smd", "ucr", "smd"]), ["smd", "ucr"])
        self.assertEqual(install.select(["all"]), install.TABLE1 + install.TABLE2)
        self.assertEqual(install.select(["table1", "table2"]), install.select(["all"]))
        with self.assertRaises(SystemExit):
            self.run_cli("unknown")
        self.assertFalse(self.data.exists())

    def test_archive_integrity_and_cache(self):
        content = b"example"
        spec = dict(
            url="https://example.org/one.zip",
            sha256=hashlib.sha256(content).hexdigest(),
        )
        with patch("src.datasets.download.subprocess.run") as run:
            run.side_effect = lambda cmd, **kw: Path(cmd[-2]).write_bytes(content)
            archive = download.fetch(spec, self.data)
            self.assertEqual(download.fetch(spec, self.data), archive)
            self.assertEqual(run.call_count, 1)
            archive.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                download.fetch(spec, self.data, offline=True)
            with self.assertRaises(FileNotFoundError):
                download.fetch(spec, self.base / "missing", offline=True)
            self.assertEqual(run.call_count, 1)

    def test_unsafe_archive(self):
        archive = self.base / "bad.zip"
        with zipfile.ZipFile(archive, "w") as f:
            f.writestr("../escape", b"invalid")
        with self.assertRaisesRegex(ValueError, "Unsafe archive path"):
            download.unpack(archive, self.data)
        self.assertFalse((self.base / "escape").exists())
        archive = self.base / "link.tar"
        with tarfile.open(archive, "w") as f:
            entry = tarfile.TarInfo("link")
            entry.type = tarfile.SYMTYPE
            entry.linkname = ".."
            f.addfile(entry)
        with self.assertRaisesRegex(ValueError, "Unexpected TAR entry"):
            download.unpack(archive, self.data)

    def test_image_archive_and_rerun(self):
        archive = self.base / "MPDD.tar.xz"
        with tarfile.open(archive, "w:xz") as f:
            for cls in CLASSES["mpdd"]:
                for name in (
                    "train/good/0.png",
                    "test/good/0.png",
                    "test/crack/1.png",
                    "ground_truth/crack/1_mask.png",
                ):
                    entry = tarfile.TarInfo(f"release/MPDD/{cls}/{name}")
                    entry.size = 1
                    f.addfile(entry, io.BytesIO(b"x"))
        self.run_cli("mpdd", "--source", archive)
        with patch("src.datasets.install.fetch") as fetch:
            self.run_cli("mpdd")
            self.run_cli("mpdd", "--check")
            fetch.assert_not_called()
        target = self.data / "mpdd/tubes/ground_truth/crack/1_mask.png"
        self.assertTrue(target.exists())
        target.unlink()
        with self.assertRaises(SystemExit):
            self.run_cli("mpdd", "--source", archive)
        self.assertFalse(target.exists())

    def test_realiad_split_archives(self):
        images = self.base / "realiad_1024"
        images.mkdir()
        good = {"anomaly_class": "OK", "image_path": "good.jpg"}
        bad = {"anomaly_class": "NG", "image_path": "bad.jpg", "mask_path": "mask.png"}
        with zipfile.ZipFile(self.base / "realiad_jsons.zip", "w") as meta:
            for cls in CLASSES["realiad"]:
                meta.writestr(
                    f"realiad_jsons/{cls}.json",
                    json.dumps({"train": [good], "test": [good, bad]}),
                )
                with zipfile.ZipFile(images / f"{cls}.zip", "w") as f:
                    for file in ("good.jpg", "bad.jpg", "mask.png"):
                        f.writestr(f"{cls}/{file}", b"image")
        self.run_cli("realiad", "--source", self.base)
        self.assertEqual(len(ImageDataset("realiad", self.data, "test")), 60)

    def test_btad_conversion_keeps_source(self):
        paths = ("train/ok", "test/ok", "test/ko", "ground_truth/ko")
        source = self.base / "BTech_Dataset_transformed"
        for code in ("01", "02", "03"):
            for split in paths:
                folder = source / code / split
                folder.mkdir(parents=True)
                Image.new("RGB", (4, 4)).save(folder / "0001.bmp")
        self.run_cli("btad", "--source", source)
        self.assertTrue((source / "03/train/ok/0001.bmp").exists())
        self.assertTrue((self.data / "btad/glass/train/ok/0001.png").is_file())
        self.assertEqual(len(ImageDataset("btad", self.data, "test")), 6)

    def test_pose_staging(self):
        source = self.base / "UBnormal"
        for split in ("training", "testing"):
            folder = source / split / "trajectories/01-0001"
            folder.mkdir(parents=True)
            np.savetxt(folder / "001.csv", np.ones((7, 35)), delimiter=",")
        for prefix in ("", "hr_bool_masks"):
            folder = source / prefix / "testing/test_frame_mask"
            folder.mkdir(parents=True)
            np.save(folder / "01_0001.npy", np.ones(7, bool))
        self.run_cli("hr_ubn", "--source", source)
        self.run_cli("hr_ubn", "--check")

    def test_incomplete_archive_is_not_installed(self):
        archive = self.base / "ucr.zip"
        with zipfile.ZipFile(archive, "w") as f:
            f.writestr(
                "FilesAreInHere/UCR_Anomaly_FullData/001_UCR_example_200_215_230.txt",
                "5 " * 401,
            )
        with self.assertRaises(SystemExit):
            self.run_cli("ucr", "--source", archive)
        self.assertFalse((self.data / "ucr_anomaly").exists())
        self.assertEqual(list(self.data.iterdir()), [])
