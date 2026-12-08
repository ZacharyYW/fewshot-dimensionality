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

## Data handling plan

Each of us downloads raw data locally. Git never holds it: `data/`, `features/`, `results/` and
`reference/sorscher/` are git-ignored. What we commit is the script that fetches each dataset, so
either of us can rebuild it from the repo.

### Rules for both datasets

- One fetch script per dataset in `scripts/`, like `fetch_reference.sh`. Every subset choice is
  seeded and file lists are sorted, so two runs give the same files.
- Extraction writes `FeatureSet` `.npz` files to `features/`. Layer, weights, preprocessing and
  projection seed go in `meta`. We share feature files, not images: whoever extracts uploads
  them to a shared Drive folder, and the other person analyses from those.
- Pilot on a small subset first. Scale up only after estimates are stable across two random
  subsets (plan step 9).
- Access agreements (NSD, ImageNet) are accepted by a team member, not by an agent.

### Split

| Dataset | Who | Needed for |
| --- | --- | --- |
| ImageNet-21k evaluation concepts | Teammate working on Sorscher's code | Steps 1–3, then the main study |
| NSD images | Other teammate | Reproducing Yu (step 4) |

The two meet at `FeatureSet` files (step 5), so neither waits on the other's raw data.

### ImageNet-21k concepts

1. Concept list: `data/evaluation_class_wnids.npy` (1,000 wnids), fetched by
   `scripts/fetch_reference.sh`.
2. Source: ask CCV whether it is on Oscar first; otherwise the winter-2021 release from
   image-net.org (registration). Download only the evaluation concepts.
3. Pilot: a seeded random subset, for example 100 concepts × 500 images, in
   `data/imagenet21k/`. Record the seed and the concept list.

### Natural Scenes Dataset (verified 2026-12-08 by listing the public bucket)

- Bucket `s3://natural-scenes-dataset` can be listed and read without an AWS account. NSD still
  asks every user to submit its Data Access Agreement first.
- Images: `nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5`, 39.6 GB, all ~73k images.
- Image table: `nsddata/experiments/nsd/nsd_stim_info_merged.csv`, 11 MB. Columns include
  `cocoId`, `cropBox`, `nsdId` and `shared1000`.
- Plan: download the CSV, select the 1,000 `shared1000` images (seen by all 8 subjects), and read
  only those rows from the HDF5 file over the network (~0.5 GB) into `data/nsd/shared1000/`,
  with `nsdId` as the image id. Remote partial reads are untested.
- Fallback: rebuild the same images from COCO using `cocoId` and `cropBox` (unverified that this
  reproduces NSD's crops exactly).
- Yu et al. do not state how many NSD images they used, so 1,000 is our choice and must be
  reported. It is enough for K = 50 and K = 100, not for their K = 1000 brain-alignment analysis,
  which we do not reproduce.
