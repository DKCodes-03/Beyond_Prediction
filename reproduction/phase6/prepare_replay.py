"""Verify the Phase 6 package and create a separate historical replay workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath


PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
FREEZE = "outputs/experiments/task67_benchmark_freeze/v1/benchmark_freeze.json"
EXPANDED_FREEZE = "outputs/experiments/expanded_oracle_replay/v1/benchmark_freeze.json"


def safe_relative_path(value: str) -> Path:
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or not path.parts
        or ".." in path.parts
        or "\\" in value
        or any(":" in part for part in path.parts)
    ):
        raise ValueError(f"unsafe package path: {value!r}")
    return Path(*path.parts)


def verify_checksums(package: Path) -> None:
    entries = (package / "checksums.sha256").read_text(encoding="ascii").splitlines()
    if not entries:
        raise ValueError("the package checksum list is empty")
    seen: set[Path] = set()
    for line in entries:
        digest, name = line.split("  ", 1)
        relative = safe_relative_path(name)
        if relative in seen:
            raise ValueError(f"duplicate checksum entry: {name}")
        seen.add(relative)
        path = package / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"checksum mismatch: {path}")
    required = {Path("artifacts.zip"), Path("expanded_source.zip"), Path("frozen_source.zip")}
    if seen != required:
        raise ValueError("checksum list does not match the packaged files")


def prepare_replay(
    destination: Path, *, package: Path = PACKAGE, root: Path = ROOT, expanded: bool = False
) -> None:
    verify_checksums(package)
    with zipfile.ZipFile(package / "artifacts.zip") as artifacts:
        names = artifacts.namelist()
        if len(set(names)) != len(names):
            raise ValueError("duplicate paths in the artifact archive")
        for name in names:
            relative = safe_relative_path(name)
            if relative.parts[0] != "outputs":
                raise ValueError(f"unexpected artifact path: {name}")
        manifest = json.loads(artifacts.read(EXPANDED_FREEZE if expanded else FREEZE))
        sources = {
            entry["path"]: entry["sha256"]
            for entry in manifest["code"]["source_files"]
        }
        for entry in manifest["data_and_manifests"] + manifest["checkpoints"]:
            name = entry["path"]
            safe_relative_path(name)
            if hashlib.sha256(artifacts.read(name)).hexdigest() != entry["sha256"]:
                raise ValueError(f"frozen artifact checksum mismatch: {name}")

        source_archive = "expanded_source.zip" if expanded else "frozen_source.zip"
        with zipfile.ZipFile(package / source_archive) as archive:
            prepare_workspace(destination, root, artifacts, archive, sources)


def prepare_workspace(
    destination: Path,
    root: Path,
    artifacts: zipfile.ZipFile,
    archive: zipfile.ZipFile,
    sources: dict[str, str],
) -> None:
    if set(archive.namelist()) != set(sources) or len(archive.namelist()) != len(sources):
        raise ValueError("frozen source archive does not match the freeze manifest")
    for name, digest in sources.items():
        safe_relative_path(name)
        if hashlib.sha256(archive.read(name)).hexdigest() != digest:
            raise ValueError(f"frozen source checksum mismatch: {name}")

    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        root / "src", destination / "src", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copytree(root / "configs", destination / "configs")
    for name in artifacts.namelist():
        path = destination / safe_relative_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(artifacts.read(name))
    for name in sources:
        path = destination / safe_relative_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read(name))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new, nonexistent replay directory")
    parser.add_argument(
        "--expanded", action="store_true", help="prepare the derived expanded-oracle replay"
    )
    args = parser.parse_args()
    prepare_replay(args.destination, expanded=args.expanded)
    print(f"Verified package and created replay workspace: {args.destination.resolve()}")


if __name__ == "__main__":
    main()
