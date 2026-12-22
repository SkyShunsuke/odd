"""DCMD-style skeleton windows and frame scoring for HR-STC and HR-UBN."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler
from torch.nn import functional as F
from torch.utils.data import Dataset

from .flow import reconstruct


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


def frame_scores(cfg, data, losses):
    """Pool overlapping windows per person, then shift and smooth each clip."""
    options = cfg["eval"]
    targets, scores = [], []
    for key, (gt, mask) in data.clips.items():
        people = []
        for section, frames in data.persons.get(key, {}).values():
            if frames.min() < 0 or frames.max() >= len(gt):
                raise ValueError(f"Expected one-based frame IDs for {key}")
            person = np.zeros(len(gt), np.float32)
            np.maximum.at(person, frames, losses[section, None])
            people.append(person)
        score = np.zeros(len(gt), np.float32)
        if people:
            score = np.mean(people, axis=0) + np.ptp(np.log1p(people), axis=0)
        if mask is not None:
            score, gt = score[mask], gt[mask]
        shift = options["shift"]
        shifted = np.pad(score, (shift, 0))[: len(score)]
        scores.append(
            gaussian_filter1d(shifted, options["sigma"])
            if options["sigma"]
            else shifted
        )
        targets.append(gt)
    return targets, np.concatenate(scores)


def draw_scores(model, x, options, gen, steps, tau):
    """Report the mean and minimum smooth-L1 window error over independent draws."""
    errors = []
    for _ in range(options["draws"]):
        noise = torch.randn(
            len(x), 2, x.shape[1], device=x.device, generator=gen
        ).transpose(1, 2)
        pred = reconstruct(model, x, None, noise, tau, steps)
        errors.append(F.smooth_l1_loss(pred, x, reduction="none").mean((1, 2)))
    errors = torch.stack(errors)
    return {"mean": errors.mean(0), "best": errors.amin(0)}


@torch.inference_mode()
def evaluate(model, cfg, data, device, steps, tau):
    options = cfg["eval"]
    gen = torch.Generator(device=device).manual_seed(options["seed"])
    predictions = {"mean": [], "best": []}
    for matrix in data.transforms:
        losses = {"mean": [], "best": []}
        for batch in data.x.split(options["batch"]):
            x = (batch @ matrix).to(device)
            with torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=cfg["train"]["precision"] == "bf16",
            ):
                results = draw_scores(model, x, options, gen, steps, tau)
            for agg, error in results.items():
                losses[agg].append(error.float().cpu().numpy())
        for agg, values in losses.items():
            labels, scores = frame_scores(cfg, data, np.concatenate(values))
            predictions[agg].append(scores)
    gt = np.concatenate(labels)
    bounds = np.cumsum([len(clip) for clip in labels])[:-1]
    metrics = {}
    for agg, transforms in predictions.items():
        average = np.mean(transforms, axis=0)
        metrics[agg + "_auroc"] = roc_auc_score(gt, average)
        clips = [
            roc_auc_score(y, score)
            for y, score in zip(labels, np.split(average, bounds))
            if 0 < y.sum() < len(y)
        ]
        metrics[agg + "_macro"] = np.mean(clips) if clips else float("nan")
    agg = options["aggregation"]
    return [
        dict(
            entity="all_clips",
            frame_auroc=metrics[agg + "_auroc"],
            macro_auroc=metrics[agg + "_macro"],
            **metrics,
        )
    ]
