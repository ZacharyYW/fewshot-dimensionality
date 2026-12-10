"""Stream ImageNet-22k (Fall 2011) shards and keep only the held-out evaluation concepts.

The Hugging Face copy (timm/imagenet-22k-wds) is ~1.2 TB in 4,096 shuffled train shards, so
there is no per-concept download. This script downloads one shard at a time, keeps images of
the wanted concepts until each has --per-concept images, then deletes the shard. Disk use stays
at one shard plus the kept images.

Requires: accepting the ImageNet terms on the dataset page and `huggingface-cli login` on the
machine that runs it (the token is never stored in the repo). Run it on Oscar, not a laptop.

Output (git-ignored), under $FSDIM_DATA or <repo>/data:
    imagenet21k/<wnid>/<key>.jpeg     kept images (bytes as distributed)
    imagenet21k/_manifest.csv         wnid, file, shard
    imagenet21k/_progress.json        finished shards and per-concept counts (for resuming)

Images are taken in shard order (shards are pre-shuffled), so a rerun keeps the same images.
Labels come from each sample's .cls index mapped through timm's imagenet22k_synsets.txt.
That mapping is unverified until checked on a real shard: run --inspect first.

    uv sync --extra data
    uv run python scripts/fetch_imagenet21k.py --inspect
    uv run python scripts/fetch_imagenet21k.py --per-concept 100
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ID = "timm/imagenet-22k-wds"
N_TRAIN_SHARDS = 4096
WNID = re.compile(r"n\d{8}")


def data_root() -> Path:
    """Data folder: $FSDIM_DATA if set (e.g. a shared Oscar folder), else <repo>/data."""
    return Path(os.environ.get("FSDIM_DATA", Path(__file__).resolve().parents[1] / "data"))


def shard_name(i: int) -> str:
    """File name of train shard i in the Hugging Face dataset, e.g. imagenet22k-train-0007.tar."""
    return f"imagenet22k-train-{i:04d}.tar"


def read_samples(tar_path: Path):
    """Yield (key, {extension: bytes}) for each webdataset sample in a tar file."""
    current_key, parts = None, {}
    with tarfile.open(tar_path) as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = Path(member.name).name
            key, _, ext = name.partition(".")
            if key != current_key:
                if current_key is not None:
                    yield current_key, parts
                current_key, parts = key, {}
            parts[ext] = tar.extractfile(member).read()
    if current_key is not None:
        yield current_key, parts


def label_of(parts: dict, index_to_wnid: list[str]) -> str:
    """WordNet id of a sample from its .cls index; cross-checked against .json when possible."""
    wnid = index_to_wnid[int(parts["cls"].decode().strip())]
    if "json" in parts:
        found = set(WNID.findall(parts["json"].decode(errors="ignore")))
        if found and wnid not in found:
            raise ValueError(f".cls maps to {wnid} but .json mentions {sorted(found)}")
    return wnid


def process_shard(tar_path: Path, shard: str, wanted: set[str], counts: dict[str, int],
                  per_concept: int, out_dir: Path, index_to_wnid: list[str]) -> list[list[str]]:
    """Save wanted images from one shard, updating counts in place. Returns manifest rows."""
    rows = []
    for key, parts in read_samples(tar_path):
        img = parts.get("jpg") or parts.get("jpeg")
        if img is None:
            continue
        wnid = label_of(parts, index_to_wnid)
        if wnid not in wanted or counts[wnid] >= per_concept:
            continue
        concept_dir = out_dir / wnid
        concept_dir.mkdir(parents=True, exist_ok=True)
        (concept_dir / f"{key}.jpeg").write_bytes(img)
        counts[wnid] += 1
        rows.append([wnid, f"{wnid}/{key}.jpeg", shard])
    return rows


def load_progress(path: Path) -> dict:
    """Finished shards and per-concept counts from a previous run, or an empty start."""
    if path.exists():
        return json.loads(path.read_text())
    return {"done_shards": [], "counts": {}}


def save_progress(path: Path, progress: dict) -> None:
    """Write progress atomically, so an interrupted job never leaves a corrupt file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(progress, indent=1, sort_keys=True))
    tmp.replace(path)


def inspect_shard(tar_path: Path, n: int = 3) -> None:
    """Print the parts of the first n samples (sizes, .cls/.json contents) to check the format."""
    for i, (key, parts) in enumerate(read_samples(tar_path)):
        if i >= n:
            break
        print(key, {ext: len(b) for ext, b in parts.items()})
        for ext in ("cls", "json", "txt"):
            if ext in parts:
                print(f"  .{ext}: {parts[ext][:300]!r}")


def main() -> None:
    """Stream shards in order, keep wanted images until every concept is full, delete each shard."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--concepts", type=Path, default=None,
                   help="wnid list (.npy); default data/heldout_concepts.npy")
    p.add_argument("--per-concept", type=int, default=100)
    p.add_argument("--max-shards", type=int, default=N_TRAIN_SHARDS)
    p.add_argument("--inspect", action="store_true",
                   help="download shard 0, print a few samples, keep nothing")
    args = p.parse_args()

    from huggingface_hub import hf_hub_download

    root = data_root()
    out_dir = root / "imagenet21k"
    tmp_dir = out_dir / "_tmp_shard"
    out_dir.mkdir(parents=True, exist_ok=True)

    def download(i: int) -> Path:
        # local_dir keeps shards out of the home-folder Hugging Face cache.
        return Path(hf_hub_download(REPO_ID, shard_name(i), repo_type="dataset",
                                    local_dir=tmp_dir))

    if args.inspect:
        path = download(0)
        inspect_shard(path)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return

    synsets = root / "class_lists" / "imagenet22k_synsets.txt"
    if not synsets.exists():
        raise SystemExit(f"{synsets} not found: run scripts/check_concepts.py first")
    index_to_wnid = [line.split()[0] for line in synsets.read_text().splitlines() if line.strip()]

    concepts_path = args.concepts or root / "heldout_concepts.npy"
    wanted = {str(w) for w in np.load(concepts_path, allow_pickle=False)}
    missing = wanted - set(index_to_wnid)
    if missing:
        raise SystemExit(f"{len(missing)} concepts are not ImageNet-22k classes: {sorted(missing)[:5]}")

    progress_path = out_dir / "_progress.json"
    progress = load_progress(progress_path)
    counts = defaultdict(int, progress["counts"])
    done = set(progress["done_shards"])
    manifest_path = out_dir / "_manifest.csv"
    new_manifest = not manifest_path.exists()

    for i in range(args.max_shards):
        if all(counts[w] >= args.per_concept for w in wanted):
            break
        name = shard_name(i)
        if name in done:
            continue
        path = download(i)
        rows = process_shard(path, name, wanted, counts, args.per_concept, out_dir, index_to_wnid)
        with open(manifest_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_manifest:
                w.writerow(["wnid", "file", "shard"])
                new_manifest = False
            w.writerows(rows)
        done.add(name)
        save_progress(progress_path, {"done_shards": sorted(done), "counts": dict(counts)})
        shutil.rmtree(tmp_dir, ignore_errors=True)
        full = sum(counts[w] >= args.per_concept for w in wanted)
        print(f"{name}: +{len(rows)} images, {full}/{len(wanted)} concepts full", flush=True)

    short = {w: counts[w] for w in wanted if counts[w] < args.per_concept}
    print(f"Done. {len(wanted) - len(short)}/{len(wanted)} concepts have {args.per_concept} images.")
    if short:
        print(f"{len(short)} concepts short, e.g. {dict(sorted(short.items())[:5])}")


if __name__ == "__main__":
    main()
