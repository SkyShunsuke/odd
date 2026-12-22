"""Normal training splits and labeled test images for image AD."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# Checkpoint label order follows the original experiments.
CLASSES = {
    "mvtec_ad": [
        "metal_nut",
        "tile",
        "screw",
        "zipper",
        "grid",
        "pill",
        "capsule",
        "transistor",
        "toothbrush",
        "cable",
        "carpet",
        "wood",
        "bottle",
        "leather",
        "hazelnut",
    ],
    "visa": [
        "candle",
        "capsules",
        "cashew",
        "chewinggum",
        "fryum",
        "macaroni1",
        "macaroni2",
        "pcb1",
        "pcb2",
        "pcb3",
        "pcb4",
        "pipe_fryum",
    ],
    "mpdd": [
        "bracket_black",
        "bracket_brown",
        "bracket_white",
        "connector",
        "metal_plate",
        "tubes",
    ],
    "realiad": [
        "audiojack",
        "bottle_cap",
        "button_battery",
        "end_cap",
        "eraser",
        "fire_hood",
        "mint",
        "phone_battery",
        "plastic_nut",
        "plastic_plug",
        "pcb",
        "porcelain_doll",
        "regulator",
        "rolled_strip_base",
        "sim_card_set",
        "switch",
        "terminalblock",
        "toothbrush",
        "toy",
        "toy_brick",
        "transistor1",
        "u_block",
        "usb",
        "usb_adaptor",
        "vcpill",
        "wooden_beads",
        "woodstick",
        "zipper",
        "mounts",
        "tape",
    ],
    "btad": ["bottle", "glass", "wood"],
    "tcad": [
        "Aluminum_Camera_Cover",
        "Aluminum_Ipad",
        "Aluminum_Middle_Frame",
        "Aluminum_New_Ipad",
        "Aluminum_New_Middle_Frame",
        "Aluminum_Pc",
        "Copper_Stator",
        "Iron_Stator",
    ],
    "mvtec_ad_2": [
        "can",
        "fruit_jelly",
        "rice",
        "sheet_metal",
        "vial",
        "wallplugs",
        "walnuts",
        "fabric",
    ],
    "mvtec_loco": [
        "breakfast_box",
        "juice_bottle",
        "pushpins",
        "screw_bag",
        "splicing_connectors",
    ],
    "grocery": [
        "cigarette_box",
        "drink_bottle",
        "drink_can",
        "food_bottle",
        "food_box",
        "food_package",
    ],
    "viaduct": [
        "aluminium_plate",
        "device_box",
        "paperclip",
        "rotary_encoder",
        "tack",
        "battery_tray",
        "drill",
        "pcb",
        "round_pill",
        "tea_bag",
        "bone_pliers",
        "ethernet_connector",
        "pink_tablet",
        "saw_blade",
        "terminal_block_a",
        "cable_end_sleeve",
        "hose_screw_fitting",
        "pipe_clamp",
        "self-tapping_bolt",
        "terminal_block_b",
        "cherry",
        "joystick",
        "pole_socket_housing",
        "shredded_corn_fine",
        "threaded_fitting",
        "coaxial_t-adapter",
        "key",
        "raspberry",
        "shredded_corn_medium",
        "valve_handle_blue",
        "cylinder_screw",
        "l-fitting",
        "redon_needle",
        "shredded_corn_rough",
        "valve_handle_red",
        "d-sub_connector",
        "mains_tester",
        "reinforcing_sleeve",
        "socket_housing",
        "vibration_sensor",
        "damper_large",
        "oblong_pill",
        "retractor",
        "strawberry",
        "white_tablet",
        "damper_small",
        "pan_screw",
        "ring_cable_lug",
        "surgical_mask",
    ],
    "mvtec_3dad": [
        "bagel",
        "cable_gland",
        "carrot",
        "cookie",
        "dowel",
        "foam",
        "peach",
        "potato",
        "rope",
        "tire",
    ],
}
BMAD = {
    "brats": "BraTS2021_slice",
    "resc": "RESC",
    "rsna": "Chest-RSNA",
    "hist": "hist_DIY",
    "camelyon": "camelyon16_256",
}
CLASSES.update({name: [folder] for name, folder in BMAD.items()})
IMAGE_ONLY = {"rsna", "camelyon"}
SIZE = 256
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


@dataclass(frozen=True)
class Sample:
    image: Path
    category: int
    anomaly: bool = False
    masks: tuple[Path, ...] = ()


def folder_samples(root, name, split, category):
    """Read MVTec-style directories and their dataset-specific mask conventions."""
    good = "ok" if name == "btad" else "good"
    pattern = "*.jpg" if name == "grocery" else "*.png"
    if name == "mvtec_ad_2" and split == "test":
        split = "test_public"
    folder = root / split
    rgb = "rgb" if name == "mvtec_3dad" else ""
    if name in BMAD and split == "test" and (folder / good / "img").is_dir():
        rgb = "img"
    for path in sorted((folder / good / rgb).glob(pattern)):
        yield Sample(path, category)
    if split == "train":
        return

    for defect in sorted(folder.iterdir()):
        if defect.name in (good, "ground_truth") or not defect.is_dir():
            continue
        for path in sorted((defect / rgb).glob(pattern)):
            mask_root = (folder if name == "mvtec_ad_2" else root) / "ground_truth"
            mask_dir = mask_root / defect.name
            if name in {"mvtec_ad", "mpdd", "mvtec_ad_2"}:
                masks = (mask_dir / f"{path.stem}_mask.png",)
            elif name == "mvtec_loco":
                masks = tuple(sorted((mask_dir / path.stem).glob("*.png")))
            elif name == "mvtec_3dad":
                masks = (defect / "gt" / path.name,)
            elif name in IMAGE_ONLY:
                masks = ()
            elif name in BMAD:
                masks = ((defect / "label" if rgb == "img" else mask_root) / path.name,)
            else:
                masks = (mask_dir / f"{path.stem}.png",)
            yield Sample(path, category, True, masks)


def visa_samples(root, rows, split, category):
    for row in sorted(rows, key=lambda r: r["image"]):
        if row["label"] not in {"normal", "anomaly"}:
            raise ValueError(f"Unknown VisA label in {row}")
        anomaly = row["label"] == "anomaly"
        if split == "train" and anomaly:
            continue
        masks = (root / row["mask"],) if anomaly and row["mask"] else ()
        yield Sample(root / row["image"], category, anomaly, masks)


def realiad_samples(root, metadata, name, split, category):
    with (metadata / f"{name}.json").open() as file:
        records = json.load(file)[split]
    base = root / name
    if (base / name).is_dir():
        base = base / name
    for record in records:
        anomaly = record["anomaly_class"] != "OK"
        if split == "train" and anomaly:
            continue
        mask = record.get("mask_path")
        yield Sample(
            base / record["image_path"],
            category,
            anomaly,
            (base / mask,) if mask else (),
        )


def viaduct_samples(folder, split, category):
    for image in sorted((folder / "normal/images").glob("*.png")):
        yield Sample(image, category)
    if split == "test":
        for image in sorted((folder / "anomaly/images").glob("*/*.png")):
            mask = folder / "anomaly/masks" / image.parent.name / image.name
            yield Sample(image, category, True, (mask,))


class ImageDataset(Dataset):
    """Index images in category order, using contiguous labels even for a single class."""

    def __init__(
        self, name, data_dir, split, category=None, meta_dir=None, image_only=False
    ):
        if split not in ("train", "test"):
            raise ValueError(f"Unknown split {split}")
        if category and category not in CLASSES[name]:
            raise ValueError(f"Unknown category {category} for {name}")
        self.classes = [category] if category else CLASSES[name]
        self.training = split == "train"
        self.pixel_metrics = (
            split == "test" and not image_only and name not in IMAGE_ONLY
        )
        self.samples = []
        self.ranges = []
        data_dir = Path(data_dir)
        root = data_dir / ("bmad" if name in BMAD else name)
        if name == "visa":
            with (root / "split_csv/1cls.csv").open(newline="") as file:
                records = [row for row in csv.DictReader(file) if row["split"] == split]
        for label, cls in enumerate(self.classes):
            if name == "visa":
                rows = [row for row in records if row["object"] == cls]
                samples = visa_samples(root, rows, split, label)
            elif name == "realiad":
                meta = (
                    Path(meta_dir)
                    if meta_dir
                    else data_dir / "realiad_meta/realiad_jsons"
                )
                samples = realiad_samples(root, meta, cls, split, label)
            elif name == "viaduct":
                samples = viaduct_samples(root / split / cls, split, label)
            else:
                samples = folder_samples(root / cls, name, split, label)
            start = len(self.samples)
            self.samples.extend(samples)
            if len(self.samples) == start:
                raise ValueError(f"No {split} images found for {cls} under {root}")
            self.ranges.append(range(start, len(self.samples)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(sample.image) as image:
            image = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        normalized = (pixels - MEAN) / STD
        if self.training:
            return normalized, sample.category
        item = {
            "image": normalized,
            "class": sample.category,
            "anomaly": sample.anomaly,
            "index": index,
        }
        if self.pixel_metrics:
            if sample.anomaly and not sample.masks:
                raise FileNotFoundError(f"No ground truth for {sample.image}")
            mask = np.zeros((SIZE, SIZE), dtype=bool)
            for path in sample.masks:
                with Image.open(path) as image:
                    image = image.convert("L").resize(
                        (SIZE, SIZE), Image.Resampling.NEAREST
                    )
                    mask |= np.asarray(image) > 0
            item["mask"] = torch.from_numpy(mask)
        return item
