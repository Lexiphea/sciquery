from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

import httpx

DATASET_NAMES = {"scidocs", "scifact", "trec-covid"}
BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"


def dataset_url(name: str) -> str:
    _validate_name(name)
    return f"{BASE_URL}/{name}.zip"


def target_dir(name: str, root: Path | str = Path("data/benchmarks")) -> Path:
    _validate_name(name)
    return Path(root) / name


def download_dataset_zip(name: str, destination: Path, client: httpx.Client | None = None) -> Path:
    _validate_name(name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    close_client = client is None
    client = client or httpx.Client(timeout=60.0, follow_redirects=True)
    try:
        with client.stream("GET", dataset_url(name)) as response:
            response.raise_for_status()
            with destination.open("wb") as handle:
                for chunk in response.iter_bytes():
                    handle.write(chunk)
    finally:
        if close_client:
            client.close()
    return destination


def extract_zip(zip_path: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        _safe_extract(archive, destination)
    nested = destination / zip_path.stem
    if nested.exists():
        return nested
    return destination


def download_beir_dataset(name: str, root: Path | str = Path("data/benchmarks")) -> Path:
    directory = target_dir(name, root)
    zip_path = directory.with_suffix(".zip")
    download_dataset_zip(name, zip_path)
    scratch = Path(tempfile.mkdtemp(dir=Path(root)))
    try:
        extracted = extract_zip(zip_path, scratch)
        if not directory.exists():
            shutil.move(str(extracted), directory)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)
    return directory


def _safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    root = destination.resolve()
    for info in archive.infolist():
        target = (destination / info.filename).resolve()
        if root != target and root not in target.parents:
            msg = f"Unsafe zip member path: {info.filename}"
            raise ValueError(msg)
    archive.extractall(destination)


def _validate_name(name: str) -> None:
    if name not in DATASET_NAMES:
        msg = f"dataset must be one of: {', '.join(sorted(DATASET_NAMES))}"
        raise ValueError(msg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a BEIR benchmark dataset.")
    parser.add_argument("name", choices=sorted(DATASET_NAMES))
    parser.add_argument("--root", default="data/benchmarks")
    args = parser.parse_args()
    path = download_beir_dataset(args.name, Path(args.root))
    print(path)


if __name__ == "__main__":
    main()
