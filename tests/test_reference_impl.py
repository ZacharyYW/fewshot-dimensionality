"""Sanity checks on the transcribed reference functions (so later parity tests are meaningful)."""

import numpy as np

from fsdim import synthetic as syn
from reference_impl import sorscher_dsvd, sorscher_mshot_err, sorscher_mshot_err_fast


def test_dsvd_equal_variance_directions():
    X = syn.gaussian_subspace(50_000, [1.0] * 5, ambient=30, seed=0)
    assert abs(sorscher_dsvd(X) - 5) < 0.1


def test_mshot_far_apart_concepts_are_perfect():
    X, y = syn.gaussian_concepts(2, 100, [1.0] * 5, ambient=50, center_scale=100.0, seed=0)
    assert sorscher_mshot_err(X[y == 0], X[y == 1], m=5) == (0.0, 0.0)
    assert sorscher_mshot_err_fast(np.random.default_rng(0), X[y == 0], X[y == 1], 5, 50) == (0.0, 0.0)


def test_mshot_identical_concepts_are_chance():
    X = syn.gaussian_subspace(4000, [1.0] * 20, ambient=20, seed=0)
    ea, eb = sorscher_mshot_err(X[:2000], X[2000:], m=5)
    assert abs((ea + eb) / 2 - 0.5) < 0.05
