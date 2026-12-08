# Step 2 results: estimator behavior (Checkpoint A)

Status: **accepted Dec 8, 2026.** All recommendations below were adopted; see "Decided changes" in the proposal. Plan: `docs/step2_plan.md`. Code:
`src/fsdim/dimension.py`, tests in `tests/test_dimension.py`, studies in
`notebooks/step2_estimator_behavior.ipynb` (figures in `results/step2/`, regenerate by running it).

All results below are on synthetic Gaussian data, mostly with a power-law spectrum
λᵢ ∝ i^(−α). Real features may behave differently; step 6 should re-check the points marked ⚑.

## What was built

- `participation_ratio`, `participation_ratio_per_concept`: exact, no eigendecomposition
  (uses trace and Frobenius norm of the smaller of Gram / scatter matrix). Matches Sorscher's
  `Dsvd` to 1e-10.
- `mle_id_pointwise`, `mle_id`: Levina–Bickel, Yu's convention by default (1/(K−1), mean over
  points), optional `bias_correction=True` (1/(K−2)); `labels=` gives the per-concept scope.
- 25 unit tests, all passing (47 in the suite). Tests confirm the uncorrected estimator's
  predicted (K−1)/(K−2) bias at low d.

One implementation issue found by the tests: brute-force neighbor distances lose precision when
points are far from the origin relative to their spacing, which is the normal case for
non-negative ReLU features. Each block is now centered before the neighbor search.

## Findings

**S1. Intrinsic dimension underestimates high dimensions, and more so at large K.**
Gaussian, n = 5,000, uncorrected (Yu's) estimator:

| true d | K = 10 | K = 20 | K = 50 | K = 100 |
| --- | --- | --- | --- | --- |
| 5 | 5.7 | 5.4 | 5.1 | 5.0 |
| 20 | 18.6 | 16.9 | 15.6 | 14.7 |
| 50 | 34.5 | 31.0 | 28.3 | 26.4 |

The estimate always increases with true d (asserted), so rankings across models survive, but
differences above d ≈ 20 are compressed. The K−2 correction matters only at small K (+12% at
K = 10, ≤ 2% at K ≥ 50).

**S2. Intrinsic dimension depends strongly on the number of points; participation ratio
barely does once n ≫ PR.** Power-law, α = 1 (population PR = 40.9):

| n | 100 | 500 | 1,000 | 5,000 |
| --- | --- | --- | --- | --- |
| PR | 30.7 | 38.7 | 39.8 | 40.5 |
| ID (K = 10, corrected) | 34.7 | 49.6 | 56.1 | 69.3 |

From 500 to 5,000 points, PR rises 5% and ID rises 40%. For a power-law spectrum ID never
converges: more points means smaller neighborhoods, where more low-variance directions count.
So ID is a function of (n, K) jointly, not a fixed property of the representation. ⚑

**S3. Random projection lowers PR by about PR·M/(M + PR + 1), and ID by ~6%.**
Projecting to M = 2,048 dims: −2.5% PR when PR ≈ 48, −19% when PR ≈ 470, −47% when
PR ≈ 1,800. The formula predicts all six tested cases within 1%. ID (K = 20, 4096 → 2048 dims)
dropped 5.8–6.2% across three seeds; we had guessed it would be negligible. How much width
matters without projection depends on the spectral decay α, which only real features can tell
us. ⚑

**S4. Pooled participation ratio goes *down* as concepts become more separable.**
20 concepts, identical within-concept geometry, only center spread varied:

| center spread / concept radius | 0 | 1 | 4 | 32 |
| --- | --- | --- | --- | --- |
| PR per concept | 12.0 | 12.0 | 12.0 | 12.0 |
| PR pooled | 163.5 | 63.6 | 20.6 | 18.3 |
| ID per concept (K = 10) | 16.5 | 16.5 | 16.5 | 16.5 |
| ID pooled (K = 10) | 19.4 | 16.5 | 16.5 | 16.5 |
| ID pooled, 200-point subsample | 29.4 | 4.7 | 2.8 | 2.5 |

- Pooled PR mixes within-concept spread with between-concept structure. When concepts
  separate, it falls toward the dimension spanned by the centers (here ≤ 19).
- Pooled ID at small K equals per-concept ID unless concepts overlap, because each point's
  neighbors stay inside its own concept.
- Subsampling the pooled set to one concept's size changes *what* ID measures: with ~10 points
  per concept, K = 10 neighbors span concepts, and the estimate collapses to the cluster layout.

## Implications for the study

1. **RQ3 now has a concrete prediction.** Per-concept PR is untouched by concept separation,
   which is what drives few-shot accuracy, while pooled PR falls as separation grows. So pooled
   PR may correlate *negatively* with accuracy even if Sorscher's per-concept PR correlates
   positively. That is one mechanism by which "lower dimension is better" and "higher dimension
   is better" can both hold. Similarly, pooled ID at small K mostly re-measures per-concept ID.
2. **Absolute values should not be compared across scopes**, only each scope's correlation with
   accuracy across models. This matches the design, which already correlates across models.

## Recommendations (accepted Dec 8, 2026)

| Open item | Recommendation | Basis |
| --- | --- | --- |
| Match sample sizes across scopes | Hold n and K fixed **across models within each scope**, rather than subsampling the pooled set to concept size. Subsampling is harmless for PR but changes what ID measures. | S2, S4 |
| Fixed n per concept | After deduplication, subsample every concept to exactly P images (e.g. 500); drop concepts with fewer. Deduplication otherwise leaves n varying per concept, and ID depends on n. | S2 |
| Vary K | Sweep K ∈ {10, 20, 50, 100} pooled, and K ∈ {10, 20, 50} per concept (needs K < P). Report K = 50 as primary to match Yu's ImageNet result. | S1, Yu |
| K−2 correction | Report Yu's uncorrected estimator as primary for comparability; it doesn't affect rankings at a fixed K. Use the correction only when comparing values across different K. | S1 |
| Feature width / projection | Compute both measures on **unprojected** features (2,048–4,096 dims is cheap here). If storage forces projection, project every model, including narrow ones, to one width and report PR with the S3 formula in mind. Revisit once real PR values are known. | S3 |

## Not settled by step 2

- How real features behave (spectral decay, actual PR and ID levels). Step 6 should rerun S2
  and S3 on ResNet50 features. ⚑
- Whether pooled PR's sensitivity to separation shows up in real models, which is the
  substance of RQ3.
