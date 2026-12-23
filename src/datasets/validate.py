"""Check the installed splits against the paths and conventions used by ODD."""

from pathlib import Path

import numpy as np
import yaml

from . import CONFIGS, pointcloud, timeseries
from .image import BMAD, ImageDataset

PROTOCOLS = {}
for kind in ("timeseries", "video", "pointcloud"):
    config = yaml.safe_load((CONFIGS / f"{kind}.yaml").read_text())
    PROTOCOLS.update(config["datasets"])


def destination(name):
    if name == "pointmae":
        return Path("pretrain_ckp/modelnet_8k.pth")
    if name in BMAD:
        return Path("bmad") / BMAD[name]
    return Path(PROTOCOLS.get(name, {}).get("root", name))


def require_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing or empty file: {path}")


def check_images(name, data_dir):
    counts = []
    for split in ("train", "test"):
        data = ImageDataset(name, data_dir, split)
        for label, indices in enumerate(data.ranges):
            anomalies = 0
            for idx in indices:
                sample = data.samples[idx]
                require_file(sample.image)
                anomalies += sample.anomaly
                if data.pixel_metrics and sample.anomaly:
                    if not sample.masks:
                        raise FileNotFoundError(f"No mask for {sample.image}")
                    for mask in sample.masks:
                        require_file(mask)
            if split == "test" and not 0 < anomalies < len(indices):
                raise ValueError(
                    f"Need normal and anomalous test images for {data.classes[label]}"
                )
        counts.append(len(data))
    return f"{counts[0]} train, {counts[1]} test images"


def check_series(name, root):
    names = (
        timeseries.MACHINES if name == "smd" else [f"{i:03d}" for i in range(1, 251)]
    )
    channels = PROTOCOLS[name]["model"]["channels"]
    for entity in names:
        for training in (True, False):
            values, labels, _ = timeseries.load_series(root, entity, training)
            if (
                len(values) < 100
                or values.shape[1] != channels
                or not np.isfinite(values.numpy()).all()
            ):
                raise ValueError(f"Invalid shape or values for {entity} under {root}")
            if labels is not None and not np.isin(labels, [0, 1]).all():
                raise ValueError(f"Expected binary labels for {entity}")
    return f"{len(names)} series"


def clip_id(path):
    return tuple(map(int, path.stem.replace("-", "_").split("_")))


def check_video(root, cfg):
    masks = {clip_id(p): p for p in (root / "testing/test_frame_mask").glob("*.npy")}
    if not masks:
        raise FileNotFoundError(f"No frame masks under {root}/testing/test_frame_mask")
    if "hr_masks" in cfg:
        hr = {clip_id(p): p for p in (root / cfg["hr_masks"]).glob("*.npy")}
        for key, mask in masks.items():
            if key not in hr or np.load(hr[key]).size != np.load(mask).size:
                raise ValueError(f"Missing or mismatched inclusion mask for {mask}")
    for split in ("training", "testing"):
        folder = root / split / "trajectories"
        tracks = list(folder.glob("*/*.csv"))
        if not tracks:
            raise FileNotFoundError(f"No trajectory CSVs under {folder}")
        for track in tracks:
            require_file(track)
            if split == "testing" and clip_id(track.parent) not in masks:
                raise ValueError(f"No frame mask for {track}")
        if np.loadtxt(tracks[0], delimiter=",", max_rows=1).size != 35:
            raise ValueError(f"Expected frame ID and 17 (x, y) pairs in {tracks[0]}")
    return f"{len(masks)} test clips"


def check(name, data_dir):
    root = data_dir / destination(name)
    if name == "pointmae":
        require_file(root)
        return "Point-MAE weights"
    if not root.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {root}")
    if name in ("smd", "ucr"):
        return check_series(name, root)
    if name in ("hr_stc", "hr_ubn"):
        return check_video(root, PROTOCOLS[name])
    if name in ("real3d_ad", "anomalyshape"):
        cfg = dict(PROTOCOLS[name], split_dir=CONFIGS / "splits")
        count = 0
        for split in ("train", "test"):
            for row in pointcloud.records(cfg, split):
                require_file(root / row.get("maskname", row["filename"]))
                count += 1
        return f"{count} point clouds"
    return check_images(name, data_dir)
