"""m-shot prototype learning between pairs of concepts (Sorscher et al. 2022)."""

from __future__ import annotations

import hashlib

import numpy as np


def _errors_for_indices(Xa: np.ndarray, Xb: np.ndarray, train_a: np.ndarray,
                        train_b: np.ndarray) -> tuple[float, float]:
    """m-shot error on concepts a and b, given which images are training images.

    Xa, Xb: (P, N) features of each concept's images.
    train_a, train_b: (E, m) integer arrays; row e lists the training images of episode e.

    In each episode the prototypes are the means of the training images. Every other image
    is classified by the nearer prototype; training images are never scored. A tie counts
    as an error. Returns (error on a's test images, error on b's test images), averaged over
    episodes.
    """
    Xa = np.asarray(Xa, dtype=np.float64)
    Xb = np.asarray(Xb, dtype=np.float64)
    # Errors don't change under translation; centering keeps the dot products accurate.
    center = np.vstack([Xa, Xb]).mean(axis=0)
    Xa, Xb = Xa - center, Xb - center

    ca = Xa[train_a].mean(axis=1)  # (E, N): prototype of a in each episode
    cb = Xb[train_b].mean(axis=1)

    # x is nearer to ca than to cb  <=>  x . (ca - cb) > (|ca|^2 - |cb|^2) / 2
    w = ca - cb                                            # (E, N)
    bias = ((ca**2).sum(axis=1) - (cb**2).sum(axis=1)) / 2  # (E,)
    wrong_a = Xa @ w.T - bias <= 0  # (P, E): a's image not strictly nearer to ca
    wrong_b = Xb @ w.T - bias >= 0  # (P, E): b's image not strictly nearer to cb

    episodes = np.arange(len(train_a))[:, None]
    test_a = np.ones(wrong_a.shape, dtype=bool)
    test_a[train_a, episodes] = False
    test_b = np.ones(wrong_b.shape, dtype=bool)
    test_b[train_b, episodes] = False

    return float(wrong_a[test_a].mean()), float(wrong_b[test_b].mean())


def prototype_error(Xa: np.ndarray, Xb: np.ndarray, m: int, n_episodes: int,
                    rng: np.random.Generator) -> tuple[float, float]:
    """Mean m-shot error on concepts a and b over random episodes.

    Each episode: draw m training examples per concept, form prototypes (class means),
    classify the remaining (held-out) examples by nearest prototype. Training and test
    examples never overlap (unlike Sorscher's default "fast" routine).

    Returns (error on a's test examples, error on b's test examples).
    """
    Pa, Pb = len(Xa), len(Xb)
    if not (1 <= m < min(Pa, Pb)):
        raise ValueError(f"need 1 <= m < P; got m={m}, P={min(Pa, Pb)}")
    if n_episodes < 1:
        raise ValueError("n_episodes must be at least 1")

    # For each episode, a random ordering of the images; the first m are the training images.
    # Sorting random numbers gives an independent permutation per row, so no image repeats
    # within an episode.
    train_a = rng.random((n_episodes, Pa)).argsort(axis=1)[:, :m]
    train_b = rng.random((n_episodes, Pb)).argsort(axis=1)[:, :m]
    return _errors_for_indices(Xa, Xb, train_a, train_b)


def _pair_rng(seed: int, key_a: str, key_b: str) -> np.random.Generator:
    """Random generator for one pair, fixed by the seed and the two concept keys.

    The keys are sorted first, so (a, b) and (b, a) get the same generator. A hash of the keys
    is used rather than Python's hash(), which changes between runs.
    """
    lo, hi = sorted((str(key_a), str(key_b)))
    digest = hashlib.sha256(f"{lo}|{hi}".encode()).digest()
    return np.random.default_rng([seed, int.from_bytes(digest[:8], "little")])


def pairwise_error_matrix(concepts: list[np.ndarray], m: int, n_episodes: int,
                          seed: int, keys: list[str] | None = None,
                          rows=None) -> np.ndarray:
    """K x K matrix; entry [a, b] is the error on concept a when paired with b. Diagonal is nan.

    concepts: list of (P, N) feature arrays, one per concept.
    keys: one id per concept (e.g. its wnid). Each pair's random draws depend only on the seed
    and the two keys, so a pair gives the same result in a pilot subset as in the full run,
    whatever the list order. Defaults to the list positions, which loses that property.
    rows: if given, compute only the pairs (i, j > i) for i in rows and leave the other
    entries NaN. Splitting range(K) into parts and adding the results (NaN as 0) gives the
    full matrix, so parts can run in parallel processes. Default: all rows.

    Mean accuracy = 1 - nanmean(matrix), Sorscher's summary statistic.
    """
    K = len(concepts)
    keys = [str(i) for i in range(K)] if keys is None else [str(k) for k in keys]
    if len(keys) != K or len(set(keys)) != K:
        raise ValueError("keys must give one unique id per concept")

    errors = np.full((K, K), np.nan)
    for i in (range(K) if rows is None else rows):
        for j in range(i + 1, K):
            rng = _pair_rng(seed, keys[i], keys[j])
            # The concept with the smaller key always goes first, so its training images are
            # drawn first; the result then doesn't depend on the order of the list.
            if keys[i] <= keys[j]:
                errors[i, j], errors[j, i] = prototype_error(concepts[i], concepts[j], m,
                                                             n_episodes, rng)
            else:
                errors[j, i], errors[i, j] = prototype_error(concepts[j], concepts[i], m,
                                                             n_episodes, rng)
    return errors


def fewshot_accuracy(errors: np.ndarray) -> float:
    """Mean few-shot accuracy from a pairwise error matrix: 1 - mean of the off-diagonal entries.

    The diagonal (NaN) is excluded explicitly, so any other NaN raises an error instead of being
    skipped silently.
    """
    errors = np.asarray(errors, dtype=np.float64)
    if errors.ndim != 2 or errors.shape[0] != errors.shape[1] or len(errors) < 2:
        raise ValueError("errors must be a square matrix with at least 2 concepts")
    off_diagonal = errors[~np.eye(len(errors), dtype=bool)]
    if np.isnan(off_diagonal).any():
        raise ValueError("errors has NaN outside the diagonal")
    return float(1.0 - off_diagonal.mean())
