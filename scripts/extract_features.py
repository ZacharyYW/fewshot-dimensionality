"""Extract features for a list of models and save one FeatureSet file per model.

Reads the model list from docs/model_inventory.csv and the images downloaded by
scripts/fetch_imagenet21k.py. For each selected model it calls
fsdim.features.extract_features on the same image list and saves the result.

Image set: every held-out concept with at least --per-concept images, P images each, chosen
with a fixed seed (fsdim.concepts.sample_images). Concepts with fewer images are dropped and
listed in each file's metadata. All models see exactly the same images in the same order.

Output (git-ignored), under $FSDIM_DATA or <repo>/data:
    features/<model>.npz      one FeatureSet per model

A model whose output file already exists is skipped, so a killed job can be resubmitted.
Use --overwrite to redo it.

Run on a GPU node (Oscar batch job):
    uv sync --extra features
    uv run python scripts/extract_features.py --list --pilot          # show what would run
    uv run python scripts/extract_features.py --models resnet50.tv_in1k
    uv run python scripts/extract_features.py --trained
    uv run python scripts/extract_features.py --models pixels     # raw-pixel floor
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np

from fsdim.concepts import list_images, sample_images
from fsdim.features import extract_features

REPO = Path(__file__).resolve().parents[1]
INVENTORY = REPO / "docs" / "model_inventory.csv"


def data_root() -> Path:
    """Data folder: $FSDIM_DATA if set (e.g. a folder in Oscar scratch), else <repo>/data."""
    return Path(os.environ.get("FSDIM_DATA", REPO / "data"))


def load_inventory(path: Path = INVENTORY) -> list[dict]:
    """Rows of the model inventory, in file order."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def is_untrained(row: dict) -> bool:
    return row["paper"] == "control"


def is_floor(row: dict) -> bool:
    """The raw-pixel floor: not a model, so neither trained nor untrained."""
    return row["paper"] == "floor"


def select_models(rows: list[dict], *, names: list[str] | None, pilot: bool,
                  trained: bool, untrained: bool) -> list[dict]:
    """Pick inventory rows by explicit names, or by the pilot / trained / untrained flags."""
    if names:
        by_name = {r["model"]: r for r in rows}
        unknown = [n for n in names if n not in by_name]
        if unknown:
            raise SystemExit(f"Not in {INVENTORY.name}: {unknown}")
        return [by_name[n] for n in names]
    chosen = [r for r in rows if not is_floor(r)]  # the pixel floor runs only by name
    if pilot:
        chosen = [r for r in chosen if r["pilot"] == "yes"]
    if trained and not untrained:
        chosen = [r for r in chosen if not is_untrained(r)]
    if untrained and not trained:
        chosen = [r for r in chosen if is_untrained(r)]
    return chosen


def build_image_list(image_dir: Path, concepts: np.ndarray, P: int,
                     seed: int) -> tuple[list[Path], list[str], list[str]]:
    """Image paths and their concept ids, P per concept, in concept-list order.

    Returns (image_paths, concept_ids, dropped_concepts). A concept is dropped if it has
    fewer than P images (or no folder).
    """
    paths: list[Path] = []
    concept_ids: list[str] = []
    dropped: list[str] = []
    for wnid in concepts:
        wnid = str(wnid)
        folder = image_dir / wnid
        files = list_images(folder) if folder.is_dir() else []
        if len(files) < P:
            dropped.append(wnid)
            continue
        chosen = sample_images(files, P, seed)
        paths.extend(chosen)
        concept_ids.extend([wnid] * len(chosen))
    return paths, concept_ids, dropped


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=None, help="model names from the inventory")
    p.add_argument("--pilot", action="store_true", help="only rows marked pilot")
    p.add_argument("--trained", action="store_true", help="only trained models")
    p.add_argument("--untrained", action="store_true", help="only untrained controls")
    p.add_argument("--per-concept", type=int, default=100, help="images per concept (P)")
    p.add_argument("--seed", type=int, default=0, help="seed for choosing images within a concept")
    p.add_argument("--concepts", type=Path, default=None,
                   help="wnid list (.npy); default $FSDIM_DATA/heldout_concepts.npy")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true", help="redo models whose file exists")
    p.add_argument("--list", action="store_true", help="print the selected models and stop")
    args = p.parse_args()

    models = select_models(load_inventory(), names=args.models, pilot=args.pilot,
                           trained=args.trained, untrained=args.untrained)
    if args.list:
        for r in models:
            print(r["model"])
        print(f"{len(models)} models")
        return

    root = data_root()
    concepts = np.load(args.concepts or root / "heldout_concepts.npy", allow_pickle=False)
    paths, concept_ids, dropped = build_image_list(root / "imagenet21k", concepts,
                                                   args.per_concept, args.seed)
    n_concepts = len(concepts) - len(dropped)
    print(f"{n_concepts} concepts x {args.per_concept} images = {len(paths)} images; "
          f"dropped {len(dropped)}: {dropped}", flush=True)

    out_dir = root / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in models:
        name = r["model"]
        out = out_dir / f"{name}.npz"
        if out.exists() and not args.overwrite:
            print(f"{name}: exists, skipped", flush=True)
            continue
        start = time.time()
        fs = extract_features(name, paths, concept_ids, batch_size=args.batch_size,
                              device=args.device)
        fs.meta.update({
            "n_concepts": n_concepts,
            "per_concept": args.per_concept,
            "image_seed": args.seed,
            "dropped_concepts": dropped,
        })
        tmp = out_dir / f"{name}.tmp.npz"
        fs.save(tmp)
        tmp.replace(out)  # only a finished file gets the final name
        print(f"{name}: {fs.features.shape} in {time.time() - start:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
