from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path


BRANCHES = ("master", "main")


def download_archive(destination: Path) -> Path:
    for branch in BRANCHES:
        url = f"https://github.com/NetManAIOps/OmniAnomaly/archive/refs/heads/{branch}.zip"
        archive_path = destination / f"OmniAnomaly-{branch}.zip"
        try:
            urllib.request.urlretrieve(url, archive_path)
            return archive_path
        except urllib.error.HTTPError:
            continue
    raise RuntimeError("Could not download OmniAnomaly archive from GitHub.")


def extract_smd(archive_path: Path, output_dir: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        root_member = next(
            name for name in archive.namelist() if name.endswith("ServerMachineDataset/")
        )
        archive.extractall(output_dir.parent)
        extracted_root = output_dir.parent / root_member.rstrip("/")
        if output_dir.exists():
            shutil.rmtree(output_dir)
        shutil.move(str(extracted_root), str(output_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the SMD dataset from OmniAnomaly.")
    parser.add_argument(
        "--output-dir",
        default="data/raw/ServerMachineDataset",
        help="Where to place the extracted ServerMachineDataset directory.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        archive_path = download_archive(tmp_path)
        extract_smd(archive_path, output_dir)

    print(f"SMD dataset is available at {output_dir}")


if __name__ == "__main__":
    main()
