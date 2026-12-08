"""Saved feature files: the boundary between feature extraction (GPU, data) and analysis (CPU).

Every analysis reads only ``FeatureSet`` files, so it can be developed on synthetic FeatureSets
before any images are available.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class FeatureSet:
    features: np.ndarray      # (n, N) float32
    image_ids: np.ndarray     # (n,) str, unique
    concept_ids: np.ndarray   # (n,) str
    meta: dict = field(default_factory=dict)  # model, layer, weights, preprocessing, projection seed, versions

    def __post_init__(self):
        n = len(self.features)
        if self.features.ndim != 2:
            raise ValueError("features must be 2-d (n, N)")
        if len(self.image_ids) != n or len(self.concept_ids) != n:
            raise ValueError("features, image_ids and concept_ids must have the same length")
        if len(np.unique(self.image_ids)) != n:
            raise ValueError("image_ids must be unique")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            features=self.features,
            image_ids=self.image_ids.astype(str),
            concept_ids=self.concept_ids.astype(str),
            meta=np.array(json.dumps(self.meta, sort_keys=True)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "FeatureSet":
        with np.load(path, allow_pickle=False) as f:
            return cls(
                features=f["features"],
                image_ids=f["image_ids"],
                concept_ids=f["concept_ids"],
                meta=json.loads(str(f["meta"])),
            )

    def by_concept(self) -> dict[str, np.ndarray]:
        """Map concept id -> (P_c, N) features, in order of first appearance."""
        order = dict.fromkeys(self.concept_ids.tolist())
        return {c: self.features[self.concept_ids == c] for c in order}


def random_projection(X: np.ndarray, out_dim: int, seed: int) -> np.ndarray:
    """Project (n, N) features to out_dim using U ~ N(0, 1/out_dim), as Sorscher et al. do.

    Unlike their code, U is seeded (record the seed in FeatureSet.meta). Returns X unchanged
    when N <= out_dim, matching their rule. Whether to project *every* model to a common
    width is an open design decision (see docs/data_requirements.md).
    """
    N = X.shape[1]
    if N <= out_dim:
        return X
    U = np.random.default_rng(seed).standard_normal((N, out_dim)) / np.sqrt(out_dim)
    return (X @ U).astype(X.dtype)


def drop_duplicates(X: np.ndarray, decimals: int = 6) -> np.ndarray:
    """Indices of rows to keep after removing exact duplicate feature vectors (first kept).

    Sorscher et al. deduplicate by vector norm, which can also drop distinct images with
    equal norms; this compares whole rows instead.
    """
    _, keep = np.unique(np.round(X, decimals), axis=0, return_index=True)
    return np.sort(keep)


def extract_features(model_name: str, image_paths, concept_ids, *, layer: str = "penultimate",
                     batch_size: int = 64, device: str = "cuda") -> FeatureSet:
    """Run a pretrained model over images and return a FeatureSet. NEEDS DATA + GPU.

    Planned contract:
      - torchvision/timm weights pinned by name (e.g. resnet50 IMAGENET1K_V1 = hub v0.6.0)
      - the model's own eval preprocessing (resize 256 / center-crop 224 for Sorscher models)
      - meta records model, weights, layer, preprocessing, library versions
    """
    raise NotImplementedError("Step 4: implement once ImageNet images are available.")
