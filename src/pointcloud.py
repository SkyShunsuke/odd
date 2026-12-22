"""Point-MAE feature caches and object-level and point-level anomaly detection."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from .flow import reconstruct
from .pointmae import PointTransformer, fps, knn_indices


def records(cfg, split):
    manifest = (
        Path(cfg.get("split_dir", "configs/splits")) / f"{cfg['split']}_{split}.json"
    )
    with manifest.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def key(record):
    return record["filename"].replace("/", "__").rsplit(".", 1)[0]


def read_cloud(root, record):
    """Use the annotated coordinates for defective test clouds to preserve point order."""
    if record.get("maskname"):
        path = root / record["maskname"]
        with path.open() as file:
            delimiter = "," if "," in file.readline() else None
        points = np.loadtxt(path, delimiter=delimiter, dtype=np.float32, ndmin=2)
        return points[:, :3], points[:, 3].astype(np.uint8)
    import open3d as o3d

    cloud = o3d.io.read_point_cloud(str(root / record["filename"]))
    if not len(cloud.points):
        raise ValueError(f"Empty point cloud {record['filename']}")
    return np.asarray(cloud.points, dtype=np.float32), np.full(
        len(cloud.points), record["label"], np.uint8
    )


def register(source, target, voxel=0.5):
    """Register centered clouds to the first training template with FPFH and RANSAC."""
    import open3d as o3d

    reg = o3d.pipelines.registration

    def describe(points):
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        down = cloud.voxel_down_sample(voxel)
        down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=2 * voxel, max_nn=30)
        )
        descriptor = reg.compute_fpfh_feature(
            down, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * voxel, max_nn=100)
        )
        return cloud, down, descriptor

    cloud, src, a = describe(source[:, [2, 0, 1]].copy())
    _, dst, b = describe(target)
    threshold = voxel * 1.5
    result = reg.registration_ransac_based_on_feature_matching(
        src,
        dst,
        a,
        b,
        True,
        threshold,
        reg.TransformationEstimationPointToPoint(False),
        3,
        [
            reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            reg.CorrespondenceCheckerBasedOnDistance(threshold),
        ],
        reg.RANSACConvergenceCriteria(100000, 0.999),
    )
    cloud.transform(result.transformation)
    return np.asarray(cloud.points)


def align(source, target, trials):
    """AnomalyShape compares four registrations with the original centered cloud."""
    source = source - source.mean(0)
    target = target - target.mean(0)
    if trials == 1:
        return register(source, target).astype(np.float32)
    tree = cKDTree(target)
    stride = max(1, len(source) // 5000)

    def distance(candidate):
        distances, _ = tree.query(candidate[::stride])
        return np.mean(distances**2)

    best = source
    error = distance(best)
    for _ in range(trials):
        candidate = register(source, target)
        value = distance(candidate)
        if value < error:
            best, error = candidate, value
    return best.astype(np.float32)


def extractor(cfg, weights, device):
    model = PointTransformer(
        num_group=cfg["groups"], group_size=cfg.get("neighbors", 128)
    )
    model.load_model_from_ckpt(weights)
    return model.requires_grad_(False).eval().to(device)


@torch.no_grad()
def extract(model, points):
    tokens, centers, _, _ = model(points[None])
    nearest = knn_indices(centers, points[None], 1, chunk=8192)
    return tokens[0], centers[0], nearest.flatten()


@torch.inference_mode()
def prepare(root, cfg, cache, weights, device):
    import open3d as o3d

    o3d.utility.random.seed(cfg["train"]["seed"])
    backbone = extractor(cfg, weights, device)
    for name in ["feat", "reg", "down"]:
        (cache / name).mkdir(parents=True, exist_ok=True)
    training = records(cfg, "train")
    templates = {}
    for record in sorted(training, key=key):
        if record["label"]:
            raise ValueError("Expected normal training point clouds")
        path = cache / "down" / f"{key(record)}.npy"
        if not path.exists():
            points, _ = read_cloud(root, record)
            if cfg.get("downsample") and len(points) > cfg["downsample"]:
                sampled, _ = fps(
                    torch.from_numpy(points).to(device)[None], cfg["downsample"]
                )
                points = sampled[0].cpu().numpy()
            np.save(path, points)
        templates.setdefault(record["clsname"], path)

    for record in training + records(cfg, "test"):
        stem = key(record)
        output = cache / "feat" / f"{stem}.npz"
        if output.exists():
            continue
        if "/train/" in record["filename"]:
            points = np.load(cache / "down" / f"{stem}.npy")
            mask = np.zeros(len(points), np.uint8)
        else:
            points, mask = read_cloud(root, record)
        template = np.load(templates[record["clsname"]]).astype(np.float64)
        points = points.astype(np.float64)
        aligned = align(points, template, cfg.get("registration_trials", 1))
        np.save(cache / "reg" / f"{stem}.npy", aligned)
        tokens, centers, nearest = extract(
            backbone, torch.from_numpy(aligned).to(device)
        )
        np.savez(
            output,
            tokens=tokens.cpu().numpy(),
            center=centers.cpu().numpy(),
            nn_map=nearest.cpu().numpy().astype(np.int32),
            mask=mask,
        )
        print(output, flush=True)
    features = torch.cat([load(cache, r)[0] for r in training])
    np.savez(
        cache / "norm_stats.npz",
        mean=features.mean(0).numpy(),
        std=features.std(0, correction=0).numpy(),
    )


def load(cache, record, test=False):
    with np.load(cache / "feat" / f"{key(record)}.npz") as data:
        tokens, centers = (
            torch.from_numpy(data["tokens"]),
            torch.from_numpy(data["center"]),
        )
        if test:
            return (
                tokens,
                centers,
                torch.from_numpy(data["nn_map"]).long(),
                data["mask"],
            )
        return tokens, centers


def stats(cache, device):
    with np.load(cache / "norm_stats.npz") as data:
        return torch.as_tensor(data["mean"], device=device), torch.as_tensor(
            data["std"], device=device
        ).clamp_min(1e-6)


def train_data(cache, cfg):
    mean, std = stats(cache, "cpu")
    train = records(cfg, "train")
    if any(r["label"] for r in train):
        raise ValueError("Expected only normal point clouds in the training split")
    tokens, centers = zip(*(load(cache, r) for r in train))
    return TensorDataset((torch.stack(tokens) - mean) / std, torch.stack(centers))


def point_scores(model, x, centers, nearest, options, gen, steps, tau):
    """Average reconstructions before projecting residual norms to original points."""
    prediction = 0
    for _ in range(options["draws"]):
        noise = torch.randn(x.shape, generator=gen, device=x.device)
        prediction = prediction + reconstruct(model, x, centers, noise, tau, steps)
    error = (prediction / options["draws"] - x).norm(dim=-1)
    kernel = options["smoothing"]
    return F.avg_pool1d(
        error[:, None, nearest], kernel, stride=1, padding=kernel // 2
    ).flatten()


@torch.inference_mode()
def evaluate(model, cache, cfg, device, steps, tau):
    options = cfg["eval"]
    gen = torch.Generator(device=device).manual_seed(options["seed"] + steps)
    mean, std = stats(cache, device)
    classes = defaultdict(list)
    for record in records(cfg, "test"):
        classes[record["clsname"]].append(record)
    rows = []
    for name, clouds in classes.items():
        labels, objects, masks, scores = [], [], [], []
        for record in clouds:
            tokens, centers, nearest, mask = load(cache, record, test=True)
            x = (tokens.to(device) - mean) / std
            points = point_scores(
                model,
                x[None],
                centers[None].to(device),
                nearest.to(device),
                options,
                gen,
                steps,
                tau,
            )
            labels.append(record["label"])
            objects.append(points.max().item())
            masks.append(mask)
            scores.append(points.cpu().numpy())
        obj = roc_auc_score(labels, objects)
        pixel = roc_auc_score(np.concatenate(masks), np.concatenate(scores))
        rows.append(
            dict(
                entity=name, object_auroc=obj, point_auroc=pixel, mad=(obj + pixel) / 2
            )
        )
    return rows
