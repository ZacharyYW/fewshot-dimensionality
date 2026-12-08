"""Across-model comparison of dimensionality measures as predictors of few-shot accuracy."""

from __future__ import annotations

import numpy as np


def bootstrap_corr(x: np.ndarray, y: np.ndarray, n_boot: int, seed: int,
                   method: str = "pearson") -> tuple[float, tuple[float, float]]:
    """Correlation and 95% bootstrap interval, resampling models (rows)."""
    raise NotImplementedError("Step 6")


def paired_corr_difference(x1: np.ndarray, x2: np.ndarray, y: np.ndarray, n_boot: int,
                           seed: int) -> tuple[float, tuple[float, float]]:
    """corr(x1, y) - corr(x2, y) with a paired bootstrap over models (same resample for both)."""
    raise NotImplementedError("Step 6")


def partial_corr(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> float:
    """corr(x, y) after regressing out `control` (e.g. ImageNet-1k top-1) from both."""
    raise NotImplementedError("Step 6")
