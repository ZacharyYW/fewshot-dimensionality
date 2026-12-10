import numpy as np
import pytest

from fsdim import synthetic as syn
from fsdim.dimension import (
    mle_id,
    mle_id_pointwise,
    participation_ratio,
    participation_ratio_per_concept,
)
from reference_impl import sorscher_dsvd


def _random_rotation(N, seed):
    return syn.random_orthonormal(N, N, np.random.default_rng(seed))


# ---------------------------------------------------------------- participation ratio: exact

@pytest.mark.parametrize("k", [1, 3, 10])
def test_pr_equal_variance_directions_is_k(k):
    # Points at +-e_i have exactly k equal covariance eigenvalues.
    E = np.eye(30)[:k]
    X = np.concatenate([E, -E])
    assert participation_ratio(X) == pytest.approx(k, rel=1e-12)


def test_pr_unequal_variances():
    # Covariance eigenvalues 4 and 1 -> (4 + 1)^2 / (16 + 1) = 25/17.
    X = np.array([[2.0, 0], [-2.0, 0], [0, 1.0], [0, -1.0]])
    assert participation_ratio(X) == pytest.approx(25 / 17, rel=1e-12)


def test_pr_invariances():
    X = np.random.default_rng(0).standard_normal((40, 12)) * np.linspace(0.1, 3, 12)
    pr = participation_ratio(X)
    assert participation_ratio(X @ _random_rotation(12, 1)) == pytest.approx(pr, rel=1e-10)
    assert participation_ratio(7.5 * X) == pytest.approx(pr, rel=1e-10)
    assert participation_ratio(X + 100.0) == pytest.approx(pr, rel=1e-10)


@pytest.mark.parametrize("shape", [(30, 100), (100, 30)])  # Gram route and scatter route
def test_pr_matches_sorscher_dsvd(shape):
    X = np.random.default_rng(2).standard_normal(shape) * np.linspace(0.2, 2, shape[1])
    assert participation_ratio(X) == pytest.approx(sorscher_dsvd(X), rel=1e-10)


@pytest.mark.parametrize("shape", [(30, 60), (60, 30)])  # Gram route and scatter route
def test_pr_matches_explicit_covariance_eigenvalues(shape):
    X = np.random.default_rng(3).standard_normal(shape)
    lam = np.linalg.eigvalsh(np.cov(X.T))
    assert participation_ratio(X) == pytest.approx(lam.sum() ** 2 / (lam**2).sum(), rel=1e-10)


@pytest.mark.parametrize("n,N", [(10, 500), (500, 8)])
def test_pr_bounded_by_min_n_minus_1_and_N(n, N):
    X = np.random.default_rng(4).standard_normal((n, N))
    assert participation_ratio(X) <= min(n - 1, N) + 1e-9


def test_pr_identical_points_raise():
    with pytest.raises(ValueError):
        participation_ratio(np.ones((5, 3)))


def test_pr_per_concept_order_and_values():
    X, y = syn.gaussian_concepts(3, 200, [1.0, 1.0], ambient=20, center_scale=50.0, seed=0)
    per = participation_ratio_per_concept(X, y)
    assert per.shape == (3,)
    for c in range(3):
        assert per[c] == pytest.approx(participation_ratio(X[y == c]), rel=1e-12)


# ---------------------------------------------------------- participation ratio: statistical

def test_pr_isotropic_gaussian():
    X = syn.gaussian_subspace(20_000, [1.0] * 20, ambient=50, seed=0)
    assert participation_ratio(X) == pytest.approx(20, rel=0.02)


# ------------------------------------------------------------- intrinsic dimension: exact

def test_id_point_is_not_its_own_neighbor():
    # If self were included, T_1 = 0 and the estimate would be undefined (log of inf).
    X = syn.uniform_cube(200, 2, ambient=5, seed=0)
    est = mle_id_pointwise(X, K=5)
    assert np.all(np.isfinite(est)) and np.all(est > 0)


def test_id_duplicates_raise():
    X = syn.uniform_cube(100, 2, ambient=5, seed=0)
    with pytest.raises(ValueError, match="duplicate"):
        mle_id_pointwise(np.concatenate([X, X[:1]]), K=5)


def test_id_K_too_large_raises():
    X = syn.uniform_cube(10, 2, ambient=5, seed=0)
    with pytest.raises(ValueError):
        mle_id_pointwise(X, K=10)  # only 9 candidate neighbors
    with pytest.raises(ValueError):
        mle_id_pointwise(X, K=1)
    with pytest.raises(ValueError):
        mle_id_pointwise(X, K=2, bias_correction=True)


def test_id_invariances():
    X = syn.uniform_cube(300, 3, ambient=10, seed=1)
    est = mle_id_pointwise(X, K=10)
    np.testing.assert_allclose(mle_id_pointwise(X @ _random_rotation(10, 2), K=10), est, rtol=1e-8)
    np.testing.assert_allclose(mle_id_pointwise(3.0 * X, K=10), est, rtol=1e-8)
    np.testing.assert_allclose(mle_id_pointwise(X + 5.0, K=10), est, rtol=1e-8)


def test_id_bias_correction_is_exact_rescaling():
    X = syn.uniform_cube(300, 3, ambient=10, seed=1)
    a = mle_id_pointwise(X, K=10)
    b = mle_id_pointwise(X, K=10, bias_correction=True)
    np.testing.assert_allclose(b, a * 8 / 9, rtol=1e-12)


def test_id_per_concept_scope_equals_each_concept_alone():
    X, y = syn.gaussian_concepts(3, 150, [1.0] * 4, ambient=20, center_scale=2.0, seed=0)
    per = mle_id_pointwise(X, K=10, labels=y)
    for c in range(3):
        np.testing.assert_allclose(per[y == c], mle_id_pointwise(X[y == c], K=10), rtol=1e-10)


def test_id_scopes_agree_for_well_separated_concepts():
    # When concepts are far apart, every point's K nearest neighbors are in its own concept.
    # Pooled distances are computed relative to a center ~1000x farther away than the
    # neighbor spacing, so allow floating-point error (~eps * 1000^2), not 1e-10.
    X, y = syn.gaussian_concepts(3, 150, [1.0] * 4, ambient=20, center_scale=1000.0, seed=0)
    np.testing.assert_allclose(mle_id_pointwise(X, K=10), mle_id_pointwise(X, K=10, labels=y),
                               rtol=1e-6)


def test_id_scopes_differ_for_overlapping_concepts():
    X, y = syn.gaussian_concepts(3, 150, [1.0] * 4, ambient=20, center_scale=0.5, seed=0)
    assert not np.allclose(mle_id_pointwise(X, K=10), mle_id_pointwise(X, K=10, labels=y))


# -------------------------------------------------------- intrinsic dimension: statistical
# Under the local Poisson model, E[uncorrected estimate] = d (K-1)/(K-2). No accuracy
# assertions for d >= 10, where the MLE is known to underestimate; see the step 2 notebook.

@pytest.mark.parametrize("d", [2, 5])
def test_id_gaussian_matches_theory(d):
    K = 10
    X = syn.gaussian_subspace(10_000, [1.0] * d, ambient=30, seed=d)
    assert mle_id(X, K) == pytest.approx(d * (K - 1) / (K - 2), rel=0.05)
    assert mle_id(X, K, bias_correction=True) == pytest.approx(d, rel=0.05)


def test_id_swiss_roll_is_two():
    X = syn.swiss_roll(5_000, ambient=3, seed=0)
    assert mle_id(X, K=10, bias_correction=True) == pytest.approx(2, abs=0.3)
