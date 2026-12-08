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
