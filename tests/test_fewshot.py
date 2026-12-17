"""Tests for m-shot prototype learning (docs/step3_plan.md, 3b)."""

import numpy as np
import pytest

from fsdim import synthetic as syn
from fsdim.fewshot import (_errors_for_indices, fewshot_accuracy, pairwise_error_matrix,
                           prototype_error)
from reference_impl import sorscher_mshot_err


def _pair(P=60, N=30, sep=3.0, seed=0):
    """Two overlapping Gaussian concepts, (P, N) each."""
    rng = np.random.default_rng(seed)
    shift = np.zeros(N)
    shift[0] = sep
    return rng.standard_normal((P, N)), rng.standard_normal((P, N)) + shift


def _concepts(K=6, P=40, N=20, seed=0):
    X, y = syn.gaussian_concepts(K, P, [1.0] * 8, ambient=N, center_scale=4.0, seed=seed)
    return [X[y == c] for c in range(K)]


# ---------------------------------------------------------------- exact

def test_matches_sorscher_mshot_err_episode_by_episode():
    Xa, Xb = _pair()
    rng = np.random.default_rng(0)
    for m in (1, 5, 10):
        for _ in range(5):
            pa, pb = rng.permutation(len(Xa)), rng.permutation(len(Xb))
            ours = _errors_for_indices(Xa, Xb, pa[None, :m], pb[None, :m])
            ref = sorscher_mshot_err(Xa[pa], Xb[pb], m)
            assert ours == pytest.approx(ref, abs=1e-12)


def test_episode_average_equals_mean_of_single_episodes():
    Xa, Xb = _pair()
    rng = np.random.default_rng(1)
    train_a = rng.random((7, len(Xa))).argsort(1)[:, :3]
    train_b = rng.random((7, len(Xb))).argsort(1)[:, :3]
    together = _errors_for_indices(Xa, Xb, train_a, train_b)
    single = np.array([_errors_for_indices(Xa, Xb, train_a[e:e + 1], train_b[e:e + 1])
                       for e in range(7)])
    np.testing.assert_allclose(together, single.mean(0))


def test_training_images_are_never_scored():
    """Identical distributions, P = 4, m = 1. Scoring the training image (always correct)
    would give error 0.375 instead of 0.5."""
    # One fixed 8-point set is not exactly at chance, so average over many random sets.
    errs = []
    for s in range(300):
        X = syn.gaussian_subspace(8, [1.0] * 5, ambient=5, seed=s)
        errs.append(np.mean(prototype_error(X[:4], X[4:], 1, 50, np.random.default_rng(s))))
    assert abs(np.mean(errs) - 0.5) < 0.02


def test_training_draws_have_no_repeats_within_an_episode():
    """With m = P - 1 there is one test image per concept; repeats would leave more."""
    Xa, Xb = _pair(P=10)
    for s in range(20):
        ea, eb = prototype_error(Xa, Xb, m=9, n_episodes=5, rng=np.random.default_rng(s))
        # Each episode scores exactly 1 image, so per-episode error is 0 or 1 and the mean
        # over 5 episodes is a multiple of 1/5.
        assert (5 * ea) == pytest.approx(round(5 * ea)) and (5 * eb) == pytest.approx(round(5 * eb))


def test_invariant_to_rotation_and_translation():
    Xa, Xb = _pair(N=30)
    rng = np.random.default_rng(5)
    Q, _ = np.linalg.qr(rng.standard_normal((30, 30)))
    t = 100 * rng.standard_normal(30)
    base = prototype_error(Xa, Xb, 5, 50, np.random.default_rng(0))
    moved = prototype_error(Xa @ Q + t, Xb @ Q + t, 5, 50, np.random.default_rng(0))
    assert moved == pytest.approx(base, abs=1e-12)


def test_seeded():
    Xa, Xb = _pair()
    a = prototype_error(Xa, Xb, 5, 20, np.random.default_rng(0))
    assert prototype_error(Xa, Xb, 5, 20, np.random.default_rng(0)) == a
    assert prototype_error(Xa, Xb, 5, 20, np.random.default_rng(1)) != a
    concepts = _concepts()
    E1 = pairwise_error_matrix(concepts, 2, 5, seed=0)
    np.testing.assert_array_equal(E1, pairwise_error_matrix(concepts, 2, 5, seed=0))
    assert not np.array_equal(E1, pairwise_error_matrix(concepts, 2, 5, seed=1),
                              equal_nan=True)


def test_rejects_bad_m_and_episodes():
    Xa, Xb = _pair(P=10)
    rng = np.random.default_rng(0)
    for m in (0, 10, 11):
        with pytest.raises(ValueError):
            prototype_error(Xa, Xb, m, 5, rng)
    with pytest.raises(ValueError):
        prototype_error(Xa, Xb[:5], 5, 5, rng)  # m must be below the smaller P
    with pytest.raises(ValueError):
        prototype_error(Xa, Xb, 2, 0, rng)


def test_accepts_float32():
    Xa, Xb = _pair()
    e64 = prototype_error(Xa, Xb, 5, 30, np.random.default_rng(0))
    e32 = prototype_error(Xa.astype(np.float32), Xb.astype(np.float32), 5, 30,
                          np.random.default_rng(0))
    assert e32 == pytest.approx(e64, abs=0.01)


def test_unequal_concept_sizes():
    Xa, Xb = _pair(P=60)
    ea, eb = prototype_error(Xa, Xb[:25], 5, 10, np.random.default_rng(0))
    assert 0 <= ea <= 1 and 0 <= eb <= 1


def test_ties_count_as_errors():
    X = np.zeros((4, 3))
    assert prototype_error(X, X.copy(), 1, 3, np.random.default_rng(0)) == (1.0, 1.0)


# ---------------------------------------------------------------- pairwise matrix

def test_matrix_shape_diagonal_and_entries():
    concepts = _concepts(K=5)
    E = pairwise_error_matrix(concepts, 3, 4, seed=0)
    assert E.shape == (5, 5)
    assert np.isnan(np.diag(E)).all()
    off = E[~np.eye(5, dtype=bool)]
    assert np.isfinite(off).all() and ((0 <= off) & (off <= 1)).all()


def test_matrix_entry_is_error_on_row_concept():
    """[a, b] is the error on a's images: make a tight and b spread out, so a is rarely wrong."""
    rng = np.random.default_rng(0)
    tight = 0.3 * rng.standard_normal((50, 10))
    spread = 3.0 * rng.standard_normal((50, 10))
    spread[:, 0] += 2.0
    E = pairwise_error_matrix([tight, spread], 5, 50, seed=0)
    assert E[0, 1] < E[1, 0]


def test_subset_matches_submatrix_of_full():
    concepts = _concepts(K=8)
    keys = [f"n{i:08d}" for i in range(8)]
    full = pairwise_error_matrix(concepts, 2, 5, seed=3, keys=keys)
    pick = [6, 1, 4]
    sub = pairwise_error_matrix([concepts[i] for i in pick], 2, 5, seed=3,
                                keys=[keys[i] for i in pick])
    np.testing.assert_array_equal(sub, full[np.ix_(pick, pick)])


def test_rows_split_adds_up_to_full():
    concepts = _concepts(K=7)
    full = pairwise_error_matrix(concepts, 2, 4, seed=0)
    parts = [pairwise_error_matrix(concepts, 2, 4, seed=0, rows=range(p, 7, 3))
             for p in range(3)]
    total = np.nansum(parts, axis=0)
    off = ~np.eye(7, dtype=bool)
    np.testing.assert_array_equal(total[off], full[off])
    assert all(np.isnan(np.diag(p)).all() for p in parts)


def test_keys_must_be_unique_and_match():
    concepts = _concepts(K=3)
    with pytest.raises(ValueError):
        pairwise_error_matrix(concepts, 2, 2, 0, keys=["a", "a", "b"])
    with pytest.raises(ValueError):
        pairwise_error_matrix(concepts, 2, 2, 0, keys=["a", "b"])


def test_fewshot_accuracy():
    E = np.array([[np.nan, 0.1, 0.3], [0.2, np.nan, 0.0], [0.4, 0.2, np.nan]])
    assert fewshot_accuracy(E) == pytest.approx(1 - 1.2 / 6)
    bad = E.copy()
    bad[0, 1] = np.nan
    with pytest.raises(ValueError):
        fewshot_accuracy(bad)
    with pytest.raises(ValueError):
        fewshot_accuracy(np.zeros((1, 1)))
    with pytest.raises(ValueError):
        fewshot_accuracy(np.zeros((2, 3)))


# ---------------------------------------------------------------- statistical

def test_far_apart_concepts_have_zero_error():
    X, y = syn.gaussian_concepts(2, 50, [1.0] * 5, ambient=40, center_scale=200.0, seed=0)
    assert prototype_error(X[y == 0], X[y == 1], 5, 20, np.random.default_rng(0)) == (0.0, 0.0)


def test_identical_distributions_give_chance():
    X = syn.gaussian_subspace(1000, [1.0] * 20, ambient=20, seed=0)
    ea, eb = prototype_error(X[:500], X[500:], 5, 200, np.random.default_rng(0))
    assert abs((ea + eb) / 2 - 0.5) < 0.02


def test_error_decreases_with_m():
    Xa, Xb = _pair(P=200, N=50, sep=2.0)
    errs = [np.mean(prototype_error(Xa, Xb, m, 200, np.random.default_rng(0)))
            for m in (1, 2, 5, 20)]
    assert all(a > b for a, b in zip(errs, errs[1:]))
    assert 0.05 < errs[-1] < errs[0] < 0.5
