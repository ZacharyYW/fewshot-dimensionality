"""NumPy transcriptions of Sorscher et al.'s reference functions, used only in parity tests.

Source: github.com/bsorsch/geometry-fewshot-learning @ fee5d47 (no license, so only the
few lines needed for comparison are transcribed here; fetch the originals with
scripts/fetch_reference.sh).
"""

import numpy as np


def sorscher_dsvd(manifold: np.ndarray) -> float:
    """Embeddings.ipynb cells 27 and 45: participation ratio from centered singular values."""
    R = np.linalg.svd(manifold - manifold.mean(0), compute_uv=False)
    return float(np.sum(R**2) ** 2 / np.sum(R**4))


def sorscher_mshot_err(Xa: np.ndarray, Xb: np.ndarray, m: int) -> tuple[float, float]:
    """generalization_error.py `mshot_err`: exact m-shot error on pre-shuffled manifolds."""
    xatrain, xatest = Xa[:m], Xa[m:]
    xbtrain, xbtest = Xb[:m], Xb[m:]
    x = np.vstack([xatrain.mean(0), xbtrain.mean(0)])
    ya = ((x[:, None] - xatest[None]) ** 2).sum(-1).argmin(0)
    yb = ((x[:, None] - xbtest[None]) ** 2).sum(-1).argmin(0)
    return float((ya != 0).mean()), float((yb != 1).mean())


def sorscher_mshot_err_fast(rng: np.random.Generator, Xa: np.ndarray, Xb: np.ndarray,
                            m: int, n_avg: int) -> tuple[float, float]:
    """generalization_error.py `mshot_err_fast`: training examples drawn with replacement and
    also used as test examples. Same semantics, memory-safe distance computation."""
    P = len(Xa)
    xabar = Xa[rng.integers(0, P, (m, n_avg))].mean(0)  # (n_avg, N)
    xbbar = Xb[rng.integers(0, P, (m, n_avg))].mean(0)

    def sqdist(X, C):
        return (X**2).sum(1)[:, None] - 2 * X @ C.T + (C**2).sum(1)[None]

    ha = -sqdist(Xa, xabar) + sqdist(Xa, xbbar)
    hb = -sqdist(Xb, xbbar) + sqdist(Xb, xabar)
    return float((ha < 0).mean()), float((hb < 0).mean())
