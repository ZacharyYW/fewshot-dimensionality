import numpy as np
import pytest

from fsdim import synthetic as syn


def test_random_orthonormal_has_orthonormal_columns():
    Q = syn.random_orthonormal(50, 7, np.random.default_rng(0))
    assert Q.shape == (50, 7)
    np.testing.assert_allclose(Q.T @ Q, np.eye(7), atol=1e-12)


def test_random_orthonormal_rejects_d_above_ambient():
    with pytest.raises(ValueError):
        syn.random_orthonormal(3, 4, np.random.default_rng(0))


def test_embed_preserves_pairwise_distances():
    rng = np.random.default_rng(1)
    z = rng.standard_normal((30, 4))
    x = syn.embed(z, 40, rng)
    dz = np.linalg.norm(z[:, None] - z[None], axis=-1)
    dx = np.linalg.norm(x[:, None] - x[None], axis=-1)
    np.testing.assert_allclose(dx, dz, atol=1e-10)


def test_gaussian_subspace_covariance_spectrum():
    v = [4.0, 2.0, 1.0]
    X = syn.gaussian_subspace(200_000, v, ambient=20, seed=0)
    eig = np.sort(np.linalg.eigvalsh(np.cov(X.T)))[::-1]
    np.testing.assert_allclose(eig[:3], v, rtol=0.02)
    assert eig[3] < 1e-10


@pytest.mark.parametrize("d", [1, 3, 8])
def test_uniform_cube_rank_is_d(d):
    X = syn.uniform_cube(500, d, ambient=30, seed=0)
    assert np.linalg.matrix_rank(X - X.mean(0), tol=1e-8) == d


def test_swiss_roll_shape_and_embedding():
    assert syn.swiss_roll(100).shape == (100, 3)
    X = syn.swiss_roll(100, ambient=10, seed=2)
    assert np.linalg.matrix_rank(X - X.mean(0), tol=1e-8) == 3


def test_gaussian_concepts_layout():
    X, labels = syn.gaussian_concepts(5, 40, [1.0] * 3, ambient=25, center_scale=10.0, seed=0)
    assert X.shape == (200, 25)
    np.testing.assert_array_equal(np.bincount(labels), [40] * 5)
    for c in range(5):
        Xc = X[labels == c]
        assert np.linalg.matrix_rank(Xc - Xc.mean(0), tol=1e-8) == 3


def test_generators_are_seeded():
    a = syn.uniform_cube(10, 2, 5, seed=3)
    b = syn.uniform_cube(10, 2, 5, seed=3)
    np.testing.assert_array_equal(a, b)
