"""Concept lists and deterministic image selection.

Sorscher et al. used ``os.listdir`` order (filesystem-dependent) and an unseeded projection,
so their exact samples cannot be reproduced. Here file order is always sorted and every
subsample is seeded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

IMAGE_EXTS = {".jpeg", ".jpg", ".png"}


def load_concept_list(path: str | Path) -> np.ndarray:
    """Load an array of WordNet ids, e.g. data/evaluation_class_wnids.npy (1000 concepts)."""
    return np.load(path, allow_pickle=False)


def list_images(concept_dir: str | Path) -> list[Path]:
    """All image files in a concept folder, sorted by name."""
    return sorted(p for p in Path(concept_dir).iterdir() if p.suffix.lower() in IMAGE_EXTS)


def sample_images(files: list[Path], P: int, seed: int) -> list[Path]:
    """A seeded random subset of at most P files, returned in sorted order."""
    if len(files) <= P:
        return list(files)
    idx = np.random.default_rng(seed).choice(len(files), size=P, replace=False)
    return [files[i] for i in sorted(idx)]


def subsample_concepts(concepts: np.ndarray, n: int, seed: int) -> np.ndarray:
    """A seeded random subset of n concepts (for pilots), in original list order."""
    idx = np.random.default_rng(seed).choice(len(concepts), size=n, replace=False)
    return concepts[np.sort(idx)]
