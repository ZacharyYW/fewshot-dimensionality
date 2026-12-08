# Step 2: dimensionality estimators

**Goal:** tested implementations of the four quantities ({participation ratio, intrinsic
dimension} × {per concept, pooled}), plus a measured account of how they behave, which settles
three open design decisions before real data arrives. No images or GPU needed.

| Part | Where | Format |
| --- | --- | --- |
| 2a. Estimators | `src/fsdim/dimension.py` | Python module (imported by later steps) |
| 2b. Unit tests | `tests/test_dimension.py` | pytest |
| 2c. Behavior studies | `notebooks/step2_estimator_behavior.ipynb` | Notebook, with assert cells |
| 2d. Checkpoint A | `docs/step2_estimators.md` | Short write-up linking the notebook |

Step 3 (few-shot) is independent of this step and can run in parallel.

## 2a. Estimators

**Participation ratio**
- Center, use float64, and take eigenvalues from the smaller of the Gram matrix (n × n, e.g. a
  500 × 2048 concept) and the covariance (N × N, e.g. 50,000 pooled points).
- Per-concept version returns one value per concept; the model score is their mean.

**MLE intrinsic dimension** (Levina–Bickel, as in Yu et al. Sec. 3.4)
- Neighbors via `sklearn.neighbors.NearestNeighbors(algorithm="brute")`, calling
  `kneighbors()` with no query so each point is excluded from its own neighbors. Brute force,
  because trees are slow at 2,048 dimensions; sklearn chunks the distances, so the pooled
  50,000-point case fits in memory.
- Any zero distance raises `ValueError`. Deduplication happens earlier, in
  `features.drop_duplicates`.
- Per concept: neighbors only from the same concept; requires K < points in that concept.
  Pooled: neighbors from any concept.
- Default matches Yu: 1/(K−1) normalization, arithmetic mean over points.
- **Pending decision:** add `bias_correction=True` (1/(K−2)). Under the local Poisson model,
  Yu's version is biased up by (K−1)/(K−2): +6% at K = 20, +33% at K = 5, so small-K
  per-concept values are not comparable to large-K pooled values without it.

## 2b. Unit tests (pytest)

Fast (seconds), seeded, rerun on every change with `uv run pytest`.

Participation ratio:
- k equal-variance directions → exactly k; variances [4, 1] → 25/17.
- Invariant to rotation, scaling, translation.
- Gram and covariance routes agree.
- Equals `reference_impl.sorscher_dsvd` to 1e-10.
- Never exceeds min(n−1, N).
- Isotropic Gaussian, d = 20, n = 20,000 → 20 within 2%.

Intrinsic dimension:
- No point is its own neighbor; duplicates raise; K too large raises.
- Invariant to rotation, scaling, translation.
- Per-concept scope on well-separated concepts equals running each concept alone.
- Gaussian, d ∈ {2, 5}, n = 10,000: ≈ d·(K−1)/(K−2) uncorrected and ≈ d corrected, within 5%.
- Swiss roll ≈ 2.
- No accuracy assertions for d ≥ 10, where MLE underestimates; that bias is measured in 2c.

## 2c. Behavior studies (notebook)

One notebook, `notebooks/step2_estimator_behavior.ipynb`, one section per study, split later
if it grows. It imports from `fsdim`; it does not redefine estimators. Each section ends with
assert cells stating the expectations the study relies on, so a later code change that breaks
them fails `uv run pytest --nbmake notebooks/`.

Realistic synthetic features: power-law spectrum λᵢ ∝ i^(−α), α ≈ 1, embedded in 2,048 dims.

| Study | Vary | Decision it informs | Example assert cells |
| --- | --- | --- | --- |
| S1 Bias vs true dimension | d from 2 to 50; K ∈ {10, 20, 50, 100}; Gaussian and cube | How far to trust ID values; usable K values | Estimate increases with d |
| S2 Sample size | n ∈ {50, 100, 250, 500, 1,000, 5,000} | Matching sample sizes across scopes (PR is capped at n−1) | PR ≤ n−1 everywhere |
| S3 Feature width | native width 512 to 4,096; with and without projection to 2,048 | One common width, or normalize by width | Projection changes ID less than PR (to check, not assume) |
| S4 Per concept vs pooled | center spread, within-concept dimension, overlap | Stated prediction for RQ3 | Well-separated concepts: pooled ID at small K ≈ per-concept ID |

Figures are saved to `results/step2/` (git-ignored). Outputs are stripped from the committed
notebook by nbstripout.

## 2d. Checkpoint A (stop and review)

Done when:
1. `uv run pytest` and `uv run pytest --nbmake notebooks/` both pass.
2. S1–S4 figures exist.
3. `docs/step2_estimators.md` records the observed bias and recommends: sample-size matching,
   the K grid, the feature-width rule, and whether to use the K−2 correction.
4. Both partners review it and update the proposal's "Proposed changes" checklist.

Only then do steps 5–6 use these estimators on real features.
