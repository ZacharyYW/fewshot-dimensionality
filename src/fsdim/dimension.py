"""Dimensionality measures: participation ratio and MLE intrinsic dimension.

Four quantities = {participation ratio, intrinsic dimension} x {per concept, pooled}.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def _as_points(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or len(X) < 2:
        raise ValueError("X must be a 2-d array (n, N) with n >= 2")
    return X


def participation_ratio(X: np.ndarray) -> float:
    """(sum lambda)^2 / sum lambda^2 for the covariance eigenvalues of (n, N) points X.

    Uses sum(lambda) = ||Xc||_F^2 and sum(lambda^2) = ||M||_F^2, where M is the smaller of
    the Gram matrix Xc Xc^T and the scatter matrix Xc^T Xc (they share nonzero eigenvalues),
    so no eigendecomposition is needed. The 1/(n-1) covariance scaling cancels.

    Equals Sorscher et al.'s Dsvd = (sum R^2)^2 / sum R^4 over centered singular values.
    Bounded above by min(n - 1, N).
    """
    Xc = _as_points(X)
    Xc = Xc - Xc.mean(0)
    n, N = Xc.shape
    M = Xc @ Xc.T if n <= N else Xc.T @ Xc
    total = np.trace(M)
    if total <= 0:
        raise ValueError("all points are identical; participation ratio is undefined")
    return float(total**2 / np.sum(M * M))


def participation_ratio_per_concept(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Participation ratio of each concept separately, in order of np.unique(labels)."""
    X = _as_points(X)
    labels = np.asarray(labels)
    return np.array([participation_ratio(X[labels == c]) for c in np.unique(labels)])


def _mle_id_block(X: np.ndarray, K: int, bias_correction: bool) -> np.ndarray:
    n = len(X)
    if K >= n:
        raise ValueError(f"K={K} needs more than K candidate neighbors; got {n - 1}")
    # Brute-force distances use ||x||^2 - 2 x.y + ||y||^2, which loses precision when points
    # are far from the origin relative to their spacing (e.g. non-negative ReLU features).
    # Centering is free (the estimate is translation invariant) and limits that error.
    X = X - X.mean(0)
    # kneighbors() with no query excludes each point from its own neighbor list.
    T, _ = NearestNeighbors(n_neighbors=K, algorithm="brute").fit(X).kneighbors()
    # Duplicates show up as (near-)zero nearest-neighbor distances. Brute-force distances are
    # computed with the dot-product trick, so exact duplicates may not give exactly 0.
    if np.any(T[:, 0] <= 1e-7 * np.median(T[:, -1])):
        raise ValueError("duplicate points found; remove them first (features.drop_duplicates)")
    log_ratios = np.log(T[:, -1:] / T[:, :-1]).sum(axis=1)  # sum_{j=1}^{K-1} log(T_K / T_j)
    if np.any(log_ratios <= 0):
        raise ValueError("some points have K equidistant neighbors; estimate is undefined")
    return (K - 2 if bias_correction else K - 1) / log_ratios


def mle_id_pointwise(X: np.ndarray, K: int, labels: np.ndarray | None = None,
                     bias_correction: bool = False) -> np.ndarray:
    """Levina-Bickel MLE of local intrinsic dimension at each point.

        m_K(x) = [ 1/(K-1) * sum_{j=1}^{K-1} log(T_K(x) / T_j(x)) ]^{-1}

    The default (1/(K-1), arithmetic mean in ``mle_id``) matches Yu et al. (2026), Sec. 3.4.

    Args:
      K: number of neighbors, excluding the point itself.
      labels: if given, neighbors are drawn only from the point's own concept
        ("per concept" scope); otherwise from all points ("pooled" scope, as in Yu).
      bias_correction: use 1/(K-2) instead (MacKay & Ghahramani). Under the local Poisson
        model the default is biased up by a factor (K-1)/(K-2).

    Returns an (n,) array aligned with the rows of X.
    Raises ValueError on duplicate points or if K is not below the number of candidates.
    """
    X = _as_points(X)
    if K < (3 if bias_correction else 2):
        raise ValueError("K must be >= 2 (>= 3 with bias_correction)")
    if labels is None:
        return _mle_id_block(X, K, bias_correction)
    labels = np.asarray(labels)
    out = np.empty(len(X))
    for c in np.unique(labels):
        idx = labels == c
        out[idx] = _mle_id_block(X[idx], K, bias_correction)
    return out


def mle_id(X: np.ndarray, K: int, labels: np.ndarray | None = None,
           bias_correction: bool = False) -> float:
    """Mean of mle_id_pointwise over points (Yu et al.'s aggregation).

    With labels, this is the mean over all points, which equals the mean of per-concept
    averages when concepts have equal sizes.
    """
    return float(np.mean(mle_id_pointwise(X, K, labels, bias_correction)))
