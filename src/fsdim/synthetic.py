"""Synthetic point clouds with known geometry, for validating estimators without real data.

Every generator takes an explicit ``seed`` and returns float64 arrays of shape (n, ambient).
"""

from __future__ import annotations

import numpy as np


def random_orthonormal(ambient: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Return an (ambient, d) matrix with orthonormal columns (a random d-dim subspace)."""
    if d > ambient:
        raise ValueError(f"d={d} cannot exceed ambient={ambient}")
    q, r = np.linalg.qr(rng.standard_normal((ambient, d)))
    # Fix signs so the result is uniformly (Haar) distributed.
    return q * np.sign(np.diag(r))


def embed(z: np.ndarray, ambient: int, rng: np.random.Generator) -> np.ndarray:
    """Isometrically embed (n, d) points into a random d-dim subspace of R^ambient."""
    return z @ random_orthonormal(ambient, z.shape[1], rng).T


def gaussian_subspace(n: int, variances, ambient: int, seed: int) -> np.ndarray:
    """Zero-mean Gaussian with the given per-axis variances, randomly rotated into R^ambient.

    The population covariance eigenvalues are exactly ``variances`` (plus zeros), so the
    population participation ratio is sum(v)^2 / sum(v^2).
    """
    rng = np.random.default_rng(seed)
    v = np.asarray(variances, dtype=float)
    z = rng.standard_normal((n, v.size)) * np.sqrt(v)
    return embed(z, ambient, rng)


def uniform_cube(n: int, d: int, ambient: int, seed: int) -> np.ndarray:
    """Uniform samples from [0, 1]^d, randomly rotated into R^ambient. Intrinsic dimension d."""
    rng = np.random.default_rng(seed)
    return embed(rng.uniform(size=(n, d)), ambient, rng)


def swiss_roll(n: int, ambient: int = 3, seed: int = 0) -> np.ndarray:
    """Standard swiss roll (a 2-dim manifold curled in 3-d), optionally embedded higher."""
    rng = np.random.default_rng(seed)
    t = 1.5 * np.pi * (1 + 2 * rng.uniform(size=n))
    h = 21 * rng.uniform(size=n)
    x = np.column_stack([t * np.cos(t), h, t * np.sin(t)])
    return x if ambient == 3 else embed(x, ambient, rng)


def gaussian_concepts(
    n_concepts: int,
    P: int,
    variances,
    ambient: int,
    center_scale: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """A set of Gaussian "concept manifolds", each in its own random subspace.

    Concept centers are drawn i.i.d. N(0, center_scale^2 / ambient * I), so the expected
    distance between two centers is about center_scale * sqrt(2).

    Returns (X, labels): X has shape (n_concepts * P, ambient), labels has shape
    (n_concepts * P,) with integer concept ids in contiguous blocks.
    """
    rng = np.random.default_rng(seed)
    v = np.asarray(variances, dtype=float)
    centers = center_scale * rng.standard_normal((n_concepts, ambient)) / np.sqrt(ambient)
    blocks = []
    for c in range(n_concepts):
        z = rng.standard_normal((P, v.size)) * np.sqrt(v)
        blocks.append(centers[c] + embed(z, ambient, rng))
    labels = np.repeat(np.arange(n_concepts), P)
    return np.concatenate(blocks), labels


def demo_results(n_trained: int = 39, n_untrained: int = 34, n_clip: int = 2,
                 seed: int = 0) -> dict[str, np.ndarray]:
    """A fake results table with the columns of scripts/compute_results.py's results.csv.

    For testing the analysis and figures before real results exist; the numbers mean nothing.
    Built-in structure, so tests can check it is recovered: among trained models a latent
    quality q raises ImageNet top-1, few-shot accuracy and per-concept participation ratio, and
    lowers pooled participation ratio and intrinsic dimension (more strongly at small K).
    Untrained controls have low accuracy and no such relation. The last row is the pixel floor;
    the last n_clip trained models are marked CLIP and have no ImageNet top-1.
    """
    rng = np.random.default_rng(seed)
    n = n_trained + n_untrained
    untrained = np.r_[np.zeros(n_trained, bool), np.ones(n_untrained, bool)]
    q = np.where(untrained, 0.0, rng.standard_normal(n))
    noise = lambda scale: scale * rng.standard_normal(n)  # noqa: E731

    cols: dict[str, np.ndarray] = {
        "model": np.array([f"trained_{i:02d}" for i in range(n_trained)]
                          + [f"untrained_{i:02d}" for i in range(n_untrained)] + ["pixels"]),
        "family": np.array([f"family_{i % 8}" for i in range(n)] + ["pixels"]),
        "untrained": np.r_[untrained, False],
        "floor": np.r_[np.zeros(n, bool), True],
        "clip": np.r_[np.arange(n) >= n_trained - n_clip, False] & np.r_[~untrained, False],
    }
    top1 = np.where(untrained, np.nan, 76 + 5 * q + noise(1.5))
    top1[n_trained - n_clip:n_trained] = np.nan
    acc5 = np.where(untrained, 0.80 + noise(0.02), 0.95 + 0.015 * q + noise(0.004))
    cols["imagenet1k_top1"] = np.r_[top1, np.nan]
    cols["n_images"] = np.full(n + 1, 98_000.0)
    cols["width"] = np.r_[rng.choice([512, 768, 1024, 2048, 4096], n), 3072].astype(float)
    cols["n_concepts"] = np.full(n + 1, 980.0)
    cols["pr_concept"] = np.r_[np.where(untrained, 8, 15) + 2.0 * q + noise(1.5), 3.0]
    cols["pr_pooled"] = np.r_[np.where(untrained, 20, 40) - 6.0 * q + noise(4.0), 10.0]
    for K in (10, 20, 50):
        cols[f"id_concept_k{K}"] = np.r_[25 - 3 * q * (10 / K) ** 0.5 + noise(1.0), 15.0]
    for K in (10, 20, 50, 100):
        cols[f"id_pooled_k{K}"] = np.r_[30 - 4 * q * (10 / K) ** 0.5 + noise(1.0), 18.0]
    floor_acc = 0.70
    for m, shift in ((1, -0.12), (2, -0.06), (3, -0.03), (5, 0.0), (10, 0.015)):
        cols[f"acc_m{m}"] = np.r_[np.clip(acc5 + shift * (1.3 - acc5), 0, 1),
                                  floor_acc + shift]
    cols["warnings"] = np.array([""] * (n + 1))
    return cols
