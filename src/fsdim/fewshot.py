"""m-shot prototype learning between pairs of concepts (Sorscher et al. 2022)."""

from __future__ import annotations

import numpy as np


def prototype_error(Xa: np.ndarray, Xb: np.ndarray, m: int, n_episodes: int,
                    rng: np.random.Generator) -> tuple[float, float]:
    """Mean m-shot error on concepts a and b over random episodes.

    Each episode: draw m training examples per concept, form prototypes (class means),
    classify the remaining (held-out) examples by nearest prototype. Training and test
    examples never overlap (unlike Sorscher's default "fast" routine).

    Distances use ||x||^2 - 2 x.c + ||c||^2 so memory stays O(P * n_episodes), not O(P * n_episodes * N).

    Returns (error on a's test examples, error on b's test examples).
    """
    raise NotImplementedError("Step 3")


def pairwise_error_matrix(concepts: list[np.ndarray], m: int, n_episodes: int,
                          seed: int) -> np.ndarray:
    """K x K matrix; entry [a, b] is the error on concept a when paired with b. Diagonal is nan.

    Mean accuracy = 1 - nanmean(matrix), Sorscher's summary statistic.
    """
    raise NotImplementedError("Step 3")
