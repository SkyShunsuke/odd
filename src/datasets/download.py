"""Download the selected release and unpack regular files in an isolated directory."""

import hashlib
import shutil
import stat
import subprocess
import tarfile
import zipfile
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit


def verify(path, expected):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing or empty file: {path}")
    if expected:
        digest = hashlib.sha256()
        with path.open("rb") as src:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(
                f"SHA-256 mismatch for {path}. Check the source and clear this file before retrying."
            )


def fetch(spec, cache, offline=False):
    """Return a cached file or directory. Offline mode never contacts a provider."""
    if not spec:
        raise ValueError(
            "Supply an archive or extracted directory with --source. See DATASETS.md."
        )
    if not offline:
        cache.mkdir(parents=True, exist_ok=True)
    if "hub" in spec:
        if not offline:
            try:
                from huggingface_hub import snapshot_download
            except ImportError as error:
                raise RuntimeError(
                    "Install huggingface_hub and request Real-IAD access. See DATASETS.md."
                ) from error
            snapshot_download(
                repo_id=spec["hub"],
                repo_type="dataset",
                revision=spec["revision"],
                allow_patterns=["realiad_1024/*.zip", "realiad_jsons.zip"],
                local_dir=cache,
                max_workers=2,
            )
        return cache

    if "drive_folder" in spec or "drive_file" in spec:
        folder = "drive_folder" in spec
        target = cache / ("tracks" if folder else spec["filename"])
        if not offline and not target.exists():
            if not shutil.which("gdown"):
                raise RuntimeError(
                    "Install gdown or use --source with a local download."
                )
            part = target.with_name(target.name + ".part")
            cmd = ["gdown", "--continue", "--no-cookies", "--output", str(part)]
            cmd += (
                ["--folder", spec["drive_folder"]] if folder else [spec["drive_file"]]
            )
            subprocess.run(cmd, check=True)
            part.rename(target)
        return target

    url = spec["url"]
    name = spec.get("filename") or Path(urlsplit(url).path).name
    target = cache / name
    if not offline and not target.exists():
        part = cache / (name + ".part")
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "3",
                "--continue-at",
                "-",
                "--output",
                str(part),
                url,
            ],
            check=True,
        )
        verify(part, spec.get("sha256"))
        part.replace(target)
    else:
        verify(target, spec.get("sha256"))
    return target


def copy_member(root, name, stream):
    """Only write below the fresh staging root. Never follow archive links."""
    path = Path(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or PureWindowsPath(name).drive:
        raise ValueError(f"Unsafe archive path: {name}")
    if "__MACOSX" in path.parts or path.name.startswith("._"):
        return
    dest = root / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as out:
        shutil.copyfileobj(stream, out, length=1024 * 1024)


def unpack(archive, root):
    """Extract ZIP, compressed TAR or RAR without applying archive permissions."""
    print(f"Unpacking {archive}", flush=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as src:
            for item in src.infolist():
                if stat.S_ISLNK(item.external_attr >> 16):
                    raise ValueError(f"Unexpected ZIP link: {item.filename}")
                if not item.is_dir():
                    with src.open(item) as stream:
                        copy_member(root, item.filename, stream)
    elif archive.suffix.lower() == ".rar":
        try:
            import rarfile
        except ImportError as error:
            raise RuntimeError(
                "RAR extraction requires rarfile and unrar or bsdtar."
            ) from error
        with rarfile.RarFile(archive) as src:
            for item in src.infolist():
                if item.is_file() and not item.file_redir:
                    with src.open(item) as stream:
                        copy_member(root, item.filename, stream)
    else:
        with tarfile.open(archive, "r|*") as src:
            for item in src:
                if item.isdir():
                    continue
                if not item.isfile():
                    raise ValueError(f"Unexpected TAR entry: {item.name}")
                with src.extractfile(item) as stream:
                    copy_member(root, item.name, stream)
