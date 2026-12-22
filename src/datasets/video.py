"""DCMD-style skeleton windows for HR-STC and HR-UBN."""

import numpy as np
import torch
from sklearn.preprocessing import RobustScaler
from torch.utils.data import Dataset


def center_pose(coords, resolution):
    """Center and scale the nonmissing joints using their padded bounding box."""
    joints = coords.reshape(len(coords), 17, 2)
    valid = joints != 0
    lo = np.where(valid, joints, np.inf).min(1)
    hi = np.where(valid, joints, -np.inf).max(1)
    empty = ~valid.any(1).all(1)
    lo[empty] = hi[empty] = 0
    pad = 0.1 * (hi - lo + 1)
    limit = np.asarray(resolution) - 1
    lo = np.clip(lo - pad, 0, limit).round()
    hi = np.clip(hi + pad, 0, limit).round()
    span = (hi - lo)[:, None]
    centered = joints - ((lo + hi) / 2)[:, None]
    return np.divide(
        centered, span, out=np.zeros_like(joints), where=valid & (span != 0)
    ).reshape(len(coords), 34)


def transforms():
    matrices = []
    for degrees, flip in [(0, False), (0, True), (90, False), (90, True), (45, False)]:
        c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
        rotation = torch.tensor([[c, -s], [s, c]], dtype=torch.float32)
        if flip:
            rotation[0] *= -1
        matrices.append(rotation.T)
    return matrices


class Trajectories(Dataset):
    """Build ordered 7-frame windows, with the training scaler applied to both splits."""

    def __init__(self, root, cfg, training, run):
        folder = root / ("training" if training else "testing") / "trajectories"
        stride = cfg["stride"] if training else 1
        length = cfg["model"]["length"] // 17
        tracks = []
        for path in sorted(folder.glob("*/*.csv")):
            data = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
            if len(data) < length:
                continue
            scene, clip = map(int, path.parent.name.replace("-", "_").split("_"))
            coords = center_pose(data[:, 1:], cfg["resolution"])
            tracks.append(
                ((scene, clip, int(path.stem)), data[:, 0].astype(int), coords)
            )
        if not tracks:
            raise ValueError(f"No complete trajectories under {folder}")
        if training:
            values = np.vstack([x for _, _, x in tracks])
            scaler = RobustScaler(quantile_range=(10, 90)).fit(
                np.where(values == 0, np.nan, values)
            )
            np.savez(run / "scaler.npz", center=scaler.center_, scale=scaler.scale_)
        with np.load(run / "scaler.npz") as state:
            center, scale = state["center"], state["scale"]
        windows = []
        self.persons = {}
        offset = 0
        for (scene, clip, person), frames, coords in tracks:
            scaled = np.where(coords == 0, 0, (coords - center) / scale)
            starts = np.arange(0, len(coords) - length + 1, stride)
            indices = starts[:, None] + np.arange(length)
            windows.append(np.nan_to_num(scaled[indices]).astype(np.float32))
            section = slice(offset, offset + len(starts))
            self.persons.setdefault((scene, clip), {})[person] = (
                section,
                frames[indices] - 1,
            )
            offset += len(starts)
        self.x = torch.from_numpy(np.concatenate(windows)).reshape(
            offset, length * 17, 2
        )
        self.transforms = transforms()
        self.clips = {}
        if not training:
            # Parse numeric IDs so paths with different zero padding still match.
            masks = {}
            if cfg.get("hr_masks"):
                for path in (root / cfg["hr_masks"]).glob("*.npy"):
                    masks[tuple(map(int, path.stem.split("_")))] = (
                        np.load(path).astype(bool).ravel()
                    )
                if not masks:
                    raise ValueError(f"Missing HR masks under {root / cfg['hr_masks']}")
            for path in sorted((root / "testing/test_frame_mask").glob("*.npy")):
                key = tuple(map(int, path.stem.split("_")))
                self.clips[key] = (np.load(path).ravel(), masks.get(key))
            if not self.clips:
                raise ValueError(f"No frame masks under {root}")

    def __len__(self):
        return len(self.x) * len(self.transforms)

    def __getitem__(self, index):
        transform, sample = divmod(index, len(self.x))
        return self.x[sample] @ self.transforms[transform], 0
