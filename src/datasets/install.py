"""Download and prepare selected ODD datasets, or check an existing installation."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import CONFIGS
from .download import fetch, unpack, verify

SOURCES = json.loads((CONFIGS / "datasets.json").read_text())
TABLE1 = ["mvtec_ad", "visa", "mpdd", "realiad"]
TABLE2 = ["hr_stc", "hr_ubn", "real3d_ad", "anomalyshape", "smd", "ucr"]
CLOUDS = {"real3d_ad", "anomalyshape"}
GROUPS = {"table1": TABLE1, "table2": TABLE2, "all": TABLE1 + TABLE2}
METADATA = Path("realiad_meta/realiad_jsons")


def locate(root, *markers):
    """Find a unique dataset root, ignoring enclosing release directories."""
    level = [root]
    while level:
        hits = [
            p for p in level if any(next(p.glob(marker), None) for marker in markers)
        ]
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise ValueError(
                f"Multiple candidates under {root}. Specify one with --source."
            )
        level = [
            p for d in level for p in d.iterdir() if not p.is_symlink() and p.is_dir()
        ]
    raise FileNotFoundError(f"Expected {' or '.join(markers)} under {root}")


def dataset_root(name, root):
    from .image import BMAD, CLASSES

    if name in BMAD:
        return locate(
            root / BMAD[name] if (root / BMAD[name]).exists() else root, "train/good"
        )
    markers = {
        "smd": ("train/machine-1-1.txt",),
        "ucr": ("001_*.txt",),
        "real3d_ad": ("airplane/train",),
        "anomalyshape": ("vase9/train",),
        "hr_stc": ("training/trajectories",),
        "hr_ubn": ("training/trajectories",),
        "visa": ("split_csv/1cls.csv",),
        "realiad": ("audiojack",),
        "viaduct": ("train/aluminium_plate",),
        "btad": ("01/train/ok", "bottle/train/ok"),
    }
    if name in markers:
        return locate(root, *markers[name])
    return locate(root, f"{CLASSES[name][0]}/train")


def transfer(src, dest, work):
    """Move staged files or copy user-supplied directories without modifying them."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.is_relative_to(work):
        src.rename(dest)
    else:
        if work.is_relative_to(src.resolve()):
            raise ValueError("Choose a data directory outside the source folder")
        shutil.copytree(src, dest)


def prepare_btad(root):
    from PIL import Image

    for code, category in (("01", "bottle"), ("02", "wood"), ("03", "glass")):
        if (root / code).is_dir():
            (root / code).rename(root / category)
    for path in root.rglob("*"):
        if path.suffix.lower() == ".bmp":
            png = path.with_suffix(".png")
            if not png.exists():
                with Image.open(path) as image:
                    image.save(png)
            path.unlink()


def prepare_realiad(src, ready):
    """The official snapshot contains 30 category ZIPs and one split ZIP."""
    from .image import CLASSES

    images = src / "realiad_1024" if (src / "realiad_1024").is_dir() else src
    for cls in CLASSES["realiad"]:
        unpack(images / f"{cls}.zip", ready / "realiad" / cls)
    meta = ready.parent / "metadata"
    unpack(src / "realiad_jsons.zip", meta)
    transfer(locate(meta, "audiojack.json"), ready / METADATA, ready.parent)


def prepare(name, src, work):
    from .validate import destination

    ready = work / "ready"
    dest = ready / destination(name)
    if name == "pointmae":
        verify(src, SOURCES[name]["sha256"])
        dest.parent.mkdir(parents=True)
        shutil.copyfile(src, dest)
        return
    if src.is_file():
        unpack(src, work / "unpacked")
        src = work / "unpacked"
    if name == "realiad" and (src / "realiad_jsons.zip").is_file():
        prepare_realiad(src, ready)
        return
    if name == "realiad":
        transfer(locate(src, "audiojack.json"), ready / METADATA, work)
    transfer(dataset_root(name, src), dest, work)
    if name == "btad":
        prepare_btad(dest)


def install(name, args, source=None):
    from .validate import check, destination

    base = args.data_dir
    paths = [destination(name)]
    if name == "realiad":
        paths.append(METADATA)
    if args.check or any((base / p).exists() for p in paths):
        if name == "pointmae":
            verify(base / paths[0], SOURCES[name]["sha256"])
        return check(name, base)

    source = source or fetch(SOURCES[name], base / "archives" / name, args.offline)
    source = source.resolve(strict=True)
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=base) as tmp:
        work = Path(tmp).resolve()
        prepare(name, source, work)
        ready = work / "ready"
        report = check(name, ready)
        for path in paths:
            target = base / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Refusing to overwrite {target}")
        for path in paths:
            (ready / path).rename(base / path)
    return report


def select(names):
    selected = []
    for name in names:
        selected.extend(GROUPS.get(name, [name]))
    return list(dict.fromkeys(selected))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datasets", nargs="*", help="Dataset IDs, table1, table2 or all (both tables)"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--list", action="store_true", help="List dataset IDs and download methods"
    )
    parser.add_argument(
        "--source", type=Path, help="Import one local archive or extracted directory"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Only use local sources or cached downloads",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--download-only", action="store_true", help="Cache archives without installing"
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Validate installed datasets without writing",
    )
    mode.add_argument(
        "--features",
        action="store_true",
        help="Also run Point-MAE preparation for selected clouds",
    )
    args = parser.parse_args(argv)
    if args.list:
        print(f"{'Dataset':15} {'Experiment':14} Source")
        for name, spec in SOURCES.items():
            group = (
                "Table 1"
                if name in TABLE1
                else "Table 2"
                if name in TABLE2
                else "Additional"
            )
            if name == "pointmae":
                group = "Weights"
            if not spec:
                provider = "Local import (--source)"
            elif "hub" in spec:
                provider = "Hugging Face (access required)"
            elif "url" in spec:
                provider = "HTTPS"
            else:
                provider = "Google Drive (gdown)"
            print(f"{name:15} {group:14} {provider}")
        return
    names = select(args.datasets)
    if not names or set(names) - SOURCES.keys():
        parser.error(
            "Choose one or more dataset IDs from --list, table1, table2 or all"
        )
    if args.source and (len(names) != 1 or args.check or args.download_only):
        parser.error("--source requires one dataset to install")
    if args.offline and args.download_only:
        parser.error("Cannot download in offline mode")
    if args.features and not CLOUDS.intersection(names):
        parser.error("--features requires a point-cloud dataset")
    args.data_dir = args.data_dir.resolve()
    if (
        args.features or {"table2", "all"}.intersection(args.datasets)
    ) and "pointmae" not in names:
        names.append("pointmae")
    failures = []
    for name in names:
        try:
            print(f"[{name}] {'Checking' if args.check else 'Preparing'}", flush=True)
            if args.download_only:
                result = fetch(SOURCES[name], args.data_dir / "archives" / name)
            else:
                source = args.source if name in args.datasets else None
                result = install(name, args, source)
            print(f"[{name}] {result}", flush=True)
        except ModuleNotFoundError as exc:
            parser.exit(
                1,
                f"{exc}. Install the project dependencies with python -m pip install -r requirements.txt\n",
            )
        except Exception as exc:
            failures.append(name)
            print(f"[{name}] {exc}", file=sys.stderr, flush=True)
    if args.features and "pointmae" not in failures:
        for name in names:
            if name in CLOUDS and name not in failures:
                subprocess.run(
                    [
                        sys.executable,
                        "main.py",
                        "prepare",
                        "--dataset",
                        name,
                        "--data-dir",
                        str(args.data_dir),
                    ],
                    cwd=CONFIGS.parent,
                    check=True,
                )
    if failures:
        parser.exit(
            1,
            f"Failed: {', '.join(failures)}. See DATASETS.md for source and layout options.\n",
        )


if __name__ == "__main__":
    main()
