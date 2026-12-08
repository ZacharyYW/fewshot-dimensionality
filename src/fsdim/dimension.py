"""Dimensionality measures: participation ratio and MLE intrinsic dimension.

Four quantities = {participation ratio, intrinsic dimension} x {per concept, pooled}.
"""

from __future__ import annotations

import numpy as np


def participation_ratio(X: np.ndarray) -> float:
    """(sum lambda)^2 / sum lambda^2 for the covariance eigenvalues of (n, N) points X.

    Contract (tests in step 2):
      - k equal-variance directions -> exactly k
      - invariant to rotation, uniform scaling, translation
      - equals Sorscher's Dsvd = (sum R^2)^2 / sum R^4 on centered singular values
      - computed via the smaller of the covariance / Gram matrix
    """
    raise NotImplementedError("Step 2")


def participation_ratio_per_concept(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Participation ratio of each concept separately, in order of np.unique(labels)."""
    raise NotImplementedError("Step 2")


def mle_id_pointwise(X: np.ndarray, K: int, labels: np.ndarray | None = None) -> np.ndarray:
    """Levina-Bickel MLE of local intrinsic dimension at each point.

        m_K(x) = [ 1/(K-1) * sum_{j=1}^{K-1} log(T_K(x) / T_j(x)) ]^{-1}

    The 1/(K-1) normalization and arithmetic averaging match Yu et al. (2026), Sec. 3.4.

    Args:
      K: number of neighbors (excluding the point itself).
      labels: if given, neighbors are drawn only from the point's own concept
        ("per concept" scope); otherwise from all points ("pooled" scope, as in Yu).

    Contract (tests in step 2):
      - a point is never its own neighbor
      - duplicate points raise ValueError (no inf/nan)
      - requires K < number of candidate neighbors
      - invariant to rotation, scaling, translation
    """
    raise NotImplementedError("Step 2")


def mle_id(X: np.ndarray, K: int, labels: np.ndarray | None = None) -> float:
    """Mean of mle_id_pointwise over points (Yu et al.'s aggregation)."""
    return float(np.mean(mle_id_pointwise(X, K, labels)))
