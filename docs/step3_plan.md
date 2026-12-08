# Step 3: few-shot prototype learning

**Goal:** a tested implementation of Sorscher's m-shot prototype task that later steps can run
on real features for every model, plus three measurements that settle how to run it: how far
Sorscher's "fast" routine is off, whether our implementation matches their theory, and how
many episodes and how much compute the full run needs. No images or GPU needed.

| Part | Where | Format |
| --- | --- | --- |
| 3a. Implementation | `src/fsdim/fewshot.py` | Python module |
| 3b. Unit tests | `tests/test_fewshot.py` | pytest |
| 3c. Behavior studies | `notebooks/step3_fewshot_behavior.ipynb` | Notebook, with assert cells |
| 3d. Checkpoint | `docs/step3_fewshot.md` | Short write-up linking the notebook |

## The task

For a pair of concepts a and b, each with P images:

1. Draw m training images from each concept, without replacement.
2. The prototype of each concept is the mean of its m training images.
3. Each remaining image (P − m per concept) is classified by its nearer prototype (Euclidean).
4. Errors on a's test images and on b's test images are recorded separately.

Repeat over E random episodes and average. The model's few-shot accuracy is 1 minus the mean
error over all ordered pairs (a, b), a ≠ b. The main analysis uses m = 5.

## What we learned from Sorscher's code

- `mshot_err` is the exact version: training and test images are disjoint. It is commented out.
- `mshot_err_fast`, the default, draws training images with replacement and tests on all P
  images, including the training images. This makes the task easier, by an unknown amount.
- The script as written crashes, defaults to m = 1, and at the default 10,000 episodes needs
  ~41 GB for one array. The notebook actually ran 5 episodes per pair.
- Ties go to concept a (`argmin` returns the first index). With continuous features ties
  essentially never happen; we count a tie as an error for both concepts and note it.
- The notebook contains several versions of the theory's signal-to-noise ratio (SNR) with
  different index conventions. We validate one against simulation rather than trusting a
  transcription.

## 3a. Implementation

**`prototype_error(Xa, Xb, m, n_episodes, rng)`**: vectorized over episodes.
- Center the pair on its joint mean first. Errors don't depend on translation, and this limits
  floating-point error in the dot-product distances, the same issue step 2 found.
- Draw training indices as an (E, m) array per concept, without replacement within an episode.
- Prototypes: (E, N) per concept. Squared distances from all 2P points to all 2E prototypes via
  ‖x‖² − 2x·c + ‖c‖²: memory O(P·E), not O(P·E·N).
- A boolean (P, E) mask removes each episode's training images from scoring.
- Returns (error on a, error on b), averaged over episodes and test images.

**Internal `_errors_for_indices(Xa, Xb, train_a, train_b)`**: same calculation with given
training indices. Lets tests compare episode-for-episode against Sorscher's `mshot_err`.

**`pairwise_error_matrix(concepts, m, n_episodes, seed, keys=None)`**: K × K matrix; entry
[a, b] is the error on concept a's test images when paired with b. The diagonal is NaN.
- Each pair gets its own random stream, derived from `seed` and the two concepts' keys
  (concept IDs). A pair's result is then the same whether it runs in a 100-concept pilot or the
  full 1,000-concept run, and doesn't depend on loop order.
- Float64 internally.

**`fewshot_accuracy(error_matrix)`**: 1 − mean of off-diagonal entries.

**Reference functions:** add `sorscher_snr(...)` to `tests/reference_impl.py`, transcribing the
simplified theory from Embeddings.ipynb cell 92:
SNR = ½ (Δ² + bias/m) / √(1/(D·m) + css + ss/m), with Δ the center distance normalized by
the concept radius, D the participation ratio, css the center–subspace overlap and ss the
subspace–subspace overlap. Predicted error = H(SNR) = ½ erfc(SNR/√2).

## 3b. Unit tests (pytest)

Exact:
- Matches `reference_impl.sorscher_mshot_err` exactly when given the same training indices.
- Training images are never scored. Test: identical distributions with P = 4, m = 1, many
  episodes. If training images were scored, error would be ≈ 0.375 instead of ≈ 0.5.
- Invariant to rotation and translation of the features, with the same seed.
- Same seed gives identical results; different seeds differ.
- Subset stability: the error matrix for a subset of concepts equals the corresponding
  submatrix of the full matrix.
- Diagonal is NaN; `fewshot_accuracy` ignores it.
- Rejects m < 1 and m ≥ P.
- Accepts float32 input.

Statistical:
- Concepts far apart: error 0.
- Identical distributions: error 0.5 ± 0.02.
- Error decreases as m increases, for a fixed pair of overlapping concepts.

## 3c. Behavior studies (notebook)

Synthetic concepts reuse step 2's setup: Gaussian concepts with a power-law within-concept
spectrum, each in its own random subspace, P = 500.

| Study | What | Decision informed | Example assert cells |
| --- | --- | --- | --- |
| F1 Fast vs exact | Mean accuracy from Sorscher's fast routine vs ours, m ∈ {1, 5}, across concept geometries (separation, within-concept dimension) | Whether published accuracies are comparable to ours, and whether the gap varies with geometry. A constant gap is harmless for correlations; a geometry-dependent gap is not. | Fast ≥ exact accuracy |
| F2 Theory check | Empirical error vs H(SNR) per pair. First a closed-form case (isotropic concepts in orthogonal subspaces, centers orthogonal to both, so css = ss = 0 and bias = 0), then general geometry | Whether our task matches the paper's theory; whether SNR can be used later as a theory-based predictor | Closed-form case: \|error − H(SNR)\| below a tolerance fixed before running |
| F3 Episodes and cost | Standard error of pair and model accuracy vs E; time per pair at P = 500, N = 2,048 | E for the full run; whether 1,000 concepts (499,500 pairs) runs on CPU or needs GPU or pair subsampling | SE at chosen E below target |

Rough cost to check in F3: one pair with E = 100 is ~4×10⁸ multiply-adds, so 100 concepts
(4,950 pairs) takes seconds to a minute on a laptop, and 1,000 concepts takes on the order of
an hour per model on CPU. Across all models that is the deciding number for the pilot-size
decision.

## 3d. Checkpoint (stop and review)

Done when:
1. `uv run pytest` and `uv run pytest --nbmake notebooks/` both pass.
2. F1–F3 figures exist in `results/step3/`.
3. `docs/step3_fewshot.md` records:
   - the fast-vs-exact gap and whether it depends on geometry;
   - how well the theory matches, and the SNR formula version we validated;
   - recommended E, and the compute plan for the full run (CPU, GPU, or pair subsampling).
4. Both partners review; accepted items go into the proposal's "Decided changes".

Steps 2 and 3 are then complete, and step 5 (reproducing 5-shot accuracy) needs only features.
