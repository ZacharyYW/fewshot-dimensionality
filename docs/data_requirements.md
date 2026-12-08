# What needs data, and what doesn't

The pipeline has one boundary: `features.py` turns images into saved `FeatureSet` files, and every
analysis reads only those files. So everything after that boundary can be built and tested on
synthetic `FeatureSet`s now.

## Can do now (no images, no GPU)

| Work | Plan step | Why it matters |
| --- | --- | --- |
| `dimension.py`: participation ratio and MLE intrinsic dimension, both scopes, with tests on synthetic data of known dimension | 2 | Gate A. Everything later depends on these being right. |
| `fewshot.py`: prototype error, exact (no train/test overlap), memory-safe, matching `reference_impl.sorscher_mshot_err` | 3 | Lets us reproduce Sorscher's numbers once data arrives. |
| Measure how far Sorscher's "fast" routine (train/test overlap) is from the exact one at m = 5, P = 500 | 3 | Tells us whether the published 5-shot numbers depend on it. |
| Estimator behaviour studies: ID bias vs true d; both measures vs P (points per concept), K, and feature width N | 2 | Settles the "match sample sizes", "vary K" and "feature width" decisions before real data. |
| Per-concept vs pooled on synthetic concept sets: build cases where they disagree | 2 | Makes RQ3 a stated prediction. |
| `analysis.py`: bootstrap r, paired difference between two correlations, partial correlation | 6 | Needed for the main result. |
| **Power simulation**: how many models are needed to tell two correlated predictors apart | before 8 | Decides whether the across-model design is feasible or needs a within-model analysis. |
| Check whether the 1000 evaluation concepts overlap with class lists from ImageNet-1k, -12k, -22k | 8 | The held-out question. Needs only public class-ID lists. |
| Model inventory: weights name, training set, feature width, layer, published ImageNet-1k top-1 | 6, 8 | Figure 1E needs these accuracies; the repo has no code for it. |
| `extract_features` tested on generated PIL images with downloaded weights (CPU) | 4 | Checks shapes, non-negative ResNet features, determinism, metadata. Downloads model weights, not a dataset. |

## Needs data

| Data | Size needed | Used for | Access |
| --- | --- | --- | --- |
| ImageNet-1k validation, ~1,000 images | small | Preprocessing check: ResNet50 top-1 ~76% (step 4) | Probably already on Oscar; ask CCV |
| ImageNet-21k, the 1,000 concepts in `data/evaluation_class_wnids.npy`, ~500 images each | ~500k images | Steps 5–10, the main study | Ask CCV whether it's on Oscar; otherwise the winter-2021 release from image-net.org (registration) |
| Natural Scenes Dataset images | ~73k images (subset unknown) | Reproducing Yu (old step 4, now after Gate C) | Data-use agreement. NSD images are COCO crops, so COCO plus NSD's crop info may be enough (unverified) |
| Brain responses (macaque IT/V4 or NSD fMRI) | — | Only if the open brain-comparison question is answered yes | — |

A GPU is needed only for feature extraction. Every analysis runs on CPU from saved files.

## Decisions the data-free work will inform

1. Project all models to one width, or normalize by width (behaviour studies).
2. Match sample sizes across scopes, and the K values to sweep (behaviour studies).
3. Across models only, or also within each model across concept pairs (power simulation).
4. Which models count as held out (class-list overlap check).
