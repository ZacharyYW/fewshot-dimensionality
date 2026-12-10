"""Fetch the NSD shared1000 images (seen by all 8 subjects) without downloading the 39.6 GB file.

Reads only the selected rows of nsd_stimuli.hdf5 over HTTP from the public NSD bucket.
Submit the NSD Data Access Agreement before using the data.

Output (git-ignored), under $FSDIM_DATA or <repo>/data:
    nsd/nsd_stim_info_merged.csv        NSD's image table (11 MB)
    nsd/shared1000/nsd{nsdId:05d}.png   425x425 RGB, lossless
    nsd/shared1000_manifest.csv         nsdId, cocoId, cocoSplit, cropBox, file

Resumable: images already on disk are skipped.

    uv sync --extra data
    uv run python scripts/fetch_nsd.py
"""

from __future__ import annotations

import argparse
import csv
import os
import urllib.request
from pathlib import Path

import numpy as np

BUCKET = "https://natural-scenes-dataset.s3.amazonaws.com"
CSV_URL = f"{BUCKET}/nsddata/experiments/nsd/nsd_stim_info_merged.csv"
HDF5_URL = f"{BUCKET}/nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5"
HDF5_KEY = "imgBrick"  # (73000, 425, 425, 3) uint8, indexed by nsdId


def data_root() -> Path:
    """Data folder: $FSDIM_DATA if set (e.g. a shared Oscar folder), else <repo>/data."""
    return Path(os.environ.get("FSDIM_DATA", Path(__file__).resolve().parents[1] / "data"))


def select_shared1000(csv_path: Path) -> list[dict]:
    """Rows of the NSD table with shared1000 == True, sorted by nsdId."""
    with open(csv_path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["shared1000"] == "True"]
    return sorted(rows, key=lambda r: int(r["nsdId"]))


def image_name(nsd_id: int) -> str:
    """File name for an NSD image id, e.g. 2950 -> nsd02950.png."""
    return f"nsd{nsd_id:05d}.png"


def write_images(h5_file, rows: list[dict], out_dir: Path) -> int:
    """Save each selected image from an open HDF5 file as PNG. Returns the number written."""
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    brick = h5_file[HDF5_KEY]
    written = 0
    for i, row in enumerate(rows):
        nsd_id = int(row["nsdId"])
        path = out_dir / image_name(nsd_id)
        if path.exists():
            continue
        img = np.asarray(brick[nsd_id])
        tmp = path.with_suffix(".tmp")
        Image.fromarray(img).save(tmp, format="PNG")
        tmp.replace(path)  # no half-written images if interrupted
        written += 1
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)
    return written


def write_manifest(rows: list[dict], path: Path) -> None:
    """CSV with nsdId, cocoId, cocoSplit, cropBox and file name for each saved image."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["nsdId", "cocoId", "cocoSplit", "cropBox", "file"])
        for r in rows:
            w.writerow([r["nsdId"], r["cocoId"], r["cocoSplit"], r["cropBox"],
                        image_name(int(r["nsdId"]))])


def main() -> None:
    """Download the image table if needed, select shared1000, read those images remotely, save them."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--limit", type=int, default=None, help="only the first N images (testing)")
    args = p.parse_args()

    import fsspec
    import h5py

    root = data_root() / "nsd"
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "nsd_stim_info_merged.csv"
    if not csv_path.exists():
        print(f"Downloading {CSV_URL}")
        urllib.request.urlretrieve(CSV_URL, csv_path)

    rows = select_shared1000(csv_path)
    if len(rows) != 1000:
        raise SystemExit(f"expected 1000 shared1000 images, found {len(rows)}")
    if args.limit:
        rows = rows[: args.limit]

    print(f"Reading {len(rows)} images from {HDF5_URL}")
    with fsspec.open(HDF5_URL, "rb", block_size=2**20) as f, h5py.File(f, "r") as h5:
        n = write_images(h5, rows, root / "shared1000")
    write_manifest(rows, root / "shared1000_manifest.csv")
    print(f"Wrote {n} new images; {len(rows)} total in {root / 'shared1000'}")


if __name__ == "__main__":
    main()
