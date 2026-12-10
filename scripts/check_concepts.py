"""Check Sorscher's 1,000 evaluation concepts against ImageNet class lists.

Reports which evaluation concepts are ImageNet-1k classes (seen in training by 1k models),
which are ImageNet-12k / -22k classes (seen by models pretrained on those), and which may be
missing from the Winter 2021 release. Writes the held-out list (evaluation concepts that are
not ImageNet-1k classes) to data/heldout_concepts.npy.

Needs only public files: the class lists that ship with timm (pinned commit) and
data/evaluation_class_wnids.npy from scripts/fetch_reference.sh. Outputs go to $FSDIM_DATA if
set, otherwise <repo>/data, so fetch_imagenet21k.py finds them.

    uv run python scripts/check_concepts.py
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Same rule as the fetch scripts: $FSDIM_DATA if set (e.g. a shared Oscar folder), else <repo>/data.
DATA = Path(os.environ.get("FSDIM_DATA", ROOT / "data"))
LISTS = DATA / "class_lists"

TIMM_SHA = "b8ad33f27aa0a46ee015c24ba3f104249accaeec"
TIMM_INFO = f"https://raw.githubusercontent.com/huggingface/pytorch-image-models/{TIMM_SHA}/timm/data/_info"
CLASS_LISTS = {
    "imagenet-1k": "imagenet_synsets.txt",
    "imagenet-12k": "imagenet12k_synsets.txt",
    "imagenet-22k (fall 2011)": "imagenet22k_synsets.txt",
    # MIIL's filtered subset of the Winter 2021 release. The full Winter 2021 list is only
    # available after accepting the ImageNet terms, so membership here is a lower bound.
    "winter-2021 (MIIL subset)": "imagenet21k_miil_w21_synsets.txt",
}
LEMMAS = "imagenet_synset_to_lemma.txt"


def fetch(name: str) -> Path:
    """Download a timm class-list file once into data/class_lists/."""
    path = LISTS / name
    if not path.exists():
        LISTS.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{TIMM_INFO}/{name}", path)
    return path


def read_wnids(path: Path) -> set[str]:
    """Set of WordNet ids (first column) in a timm class-list file."""
    return {line.split()[0] for line in path.read_text().splitlines() if line.strip()}


def main() -> None:
    """Compare the evaluation concepts with each class list, print the report, save held-out ids."""
    # fetch_reference.sh always writes the concept list to <repo>/data.
    eval_path = next((p for p in (DATA / "evaluation_class_wnids.npy",
                                  ROOT / "data" / "evaluation_class_wnids.npy") if p.exists()), None)
    if eval_path is None:
        raise SystemExit("evaluation_class_wnids.npy not found: run scripts/fetch_reference.sh first")
    evaluation = [str(w) for w in np.load(eval_path, allow_pickle=False)]
    concepts = set(evaluation)
    lists = {label: read_wnids(fetch(f)) for label, f in CLASS_LISTS.items()}
    lemma = dict(
        line.split("\t", 1) for line in fetch(LEMMAS).read_text().splitlines() if "\t" in line
    )

    print(f"Evaluation concepts: {len(evaluation)} ({len(concepts)} unique)\n")
    for label, wnids in lists.items():
        print(f"{label:28s} {len(wnids):6d} classes, contains {len(concepts & wnids):4d}")

    def show(title: str, wnids: set[str]) -> None:
        print(f"\n{title}: {len(wnids)}")
        for w in sorted(wnids):
            print(f"  {w}  {lemma.get(w, '?')}")

    in_1k = concepts & lists["imagenet-1k"]
    show("Evaluation concepts that are ImageNet-1k classes (not held out)", in_1k)
    show("Not in ImageNet-12k", concepts - lists["imagenet-12k"])
    show("Not confirmed in Winter 2021 (absent from MIIL subset)",
         concepts - lists["winter-2021 (MIIL subset)"])
    missing_fall = concepts - lists["imagenet-22k (fall 2011)"]
    show("Missing from Fall 2011", missing_fall)

    heldout = np.array([w for w in evaluation if w not in in_1k])
    np.save(DATA / "heldout_concepts.npy", heldout)
    print(f"\nWrote {len(heldout)} held-out concepts to {DATA / 'heldout_concepts.npy'}")


if __name__ == "__main__":
    main()
