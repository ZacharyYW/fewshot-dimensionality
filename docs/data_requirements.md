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
| ~~Check whether the 1000 evaluation concepts overlap with class lists from ImageNet-1k, -12k, -22k~~ Done: `scripts/check_concepts.py`, results under "Data handling plan" | 8 | The held-out question. Needs only public class-ID lists. |
| Model inventory: weights name, training set, feature width, layer, published ImageNet-1k top-1 | 6, 8 | Figure 1E needs these accuracies; the repo has no code for it. |
| `extract_features` tested on generated PIL images with downloaded weights (CPU) | 4 | Checks shapes, non-negative ResNet features, determinism, metadata. Downloads model weights, not a dataset. |

## Needs data

| Data | Size needed | Used for | Access |
| --- | --- | --- | --- |
| ImageNet-1k validation, ~1,000 images | small | Preprocessing check: ResNet50 top-1 ~76% (step 4) | Probably already on Oscar; ask CCV |
| ImageNet-21k (Fall 2011 release), the 992 held-out concepts in `data/heldout_concepts.npy`; pilot 100 images each | ~100k images (pilot), ~500k (full) | Steps 1–3 and 5–10, the main study | Ask course staff, then CCV, whether it's on Oscar; otherwise `timm/imagenet-22k-wds` on Hugging Face (ImageNet terms) via `scripts/fetch_imagenet21k.py` |
| Natural Scenes Dataset images, the 1,000 `shared1000` images | 1,000 images (~0.5 GB) | Reproducing Yu (old step 4, now after Gate C) | Data Access Agreement, then `scripts/fetch_nsd.py` (reads only these images from the public bucket) |
| Brain responses (macaque IT/V4 or NSD fMRI) | — | Only if the open brain-comparison question is answered yes | — |

A GPU is needed only for feature extraction. Every analysis runs on CPU from saved files.

## Decisions the data-free work will inform

1. Project all models to one width, or normalize by width (behaviour studies).
2. Match sample sizes across scopes, and the K values to sweep (behaviour studies).
3. Across models only, or also within each model across concept pairs (power simulation).
4. Which models count as held out (class-list overlap check).

## Data handling plan

Raw data and features live on Oscar, never in git: `data/`, `features/`, `results/` and
`reference/sorscher/` are git-ignored. What we commit is the script that fetches each dataset, so
either of us can rebuild it from the repo.

### Who does what

| Work | Who |
| --- | --- |
| All data: access, fetch scripts, data checks, running feature extraction | wung-josh |
| Sorscher's code and the analysis functions in `src/fsdim/` | ZacharyYW |

The two meet at `FeatureSet` files, so analysis never waits on raw data.

### Rules for both datasets

- One fetch script per dataset in `scripts/`. Every subset choice is deterministic (seeded, or
  in a fixed order) and file lists are sorted, so two runs give the same files.
- Scripts read the data location from `$FSDIM_DATA` (default `<repo>/data`), never a personal
  path.
- Extraction writes `FeatureSet` `.npz` files to `features/`. Layer, weights, preprocessing and
  projection seed go in `meta`.
- Pilot on a small subset first. Scale up only after estimates are stable across two random
  subsets (plan step 9).
- Access agreements (NSD, ImageNet) are accepted by a team member, not by an agent. Tokens stay
  in the user's Oscar login, never in the repo.

### Compute and storage (Oscar)

- Downloads and feature extraction run on Oscar as batch jobs, not on laptops. A laptop has no
  CUDA GPU and the ImageNet download reads hundreds of GB.
- Data is downloaded once and shared: ask the course staff (then CCV) for an Oscar project
  folder both of us can read and write. Oscar scratch may be purged, so final images and
  features must not live only there.
- If there is no shared folder: images stay in wung-josh's own Oscar space (a non-purged
  folder if the account has one, per CCV's storage docs), since only the data side needs them.
  Only `FeatureSet` files are shared, through a shared Drive folder, and analysis runs from those.
  If scratch is wiped, the fetch scripts rebuild the same images (deterministic), at the cost
  of download time. CCV may also allow read access to one personal folder.
- `slurm/template.sbatch` is a generic job file with placeholders. Filled-in copies are named
  `slurm/*.local.sbatch` and are git-ignored, as are `slurm/logs/`.
- Packages for the fetch scripts are in the optional `data` group: `uv sync --extra data`.

### ImageNet-21k concepts

Concept check (`scripts/check_concepts.py`, public class lists from timm at a pinned commit):

- All 1,000 evaluation concepts are in the Fall 2011 release (21,841 classes).
- 8 are ImageNet-1k classes, so not held out: tiger cat, ringlet, ram, pier, spindle,
  washbasin, menu, rose hip. Dropping them leaves **992 held-out concepts**, written to
  `data/heldout_concepts.npy`.
- 993 are ImageNet-12k classes and all 1,000 are ImageNet-22k classes, so models pretrained on
  12k or 22k have seen nearly every concept. Few-shot models are therefore **ImageNet-1k-trained
  only**.
- The full Winter 2021 class list is behind the ImageNet terms. 993 concepts are confirmed in it
  (via MIIL's subset); 7 are unconfirmed (floor, frieze, scull, trestle, paper, tor, rosebud).
  So we use the Fall 2011 release.

Getting the images, in order of preference:

1. The lab's or CCV's copy on Oscar, if one exists (ask course staff, then CCV). Such copies
   are usually one folder (or one `.tar`) per concept, named by wnid. Use: for each id in
   `data/heldout_concepts.npy`, find its folder, take a seeded subset with
   `fsdim.concepts.sample_images`, and link (not copy) the files into `data/imagenet21k/<wnid>/`.
   This needs a small selection script, not written yet, once the copy's layout is known.
2. Otherwise `timm/imagenet-22k-wds` on Hugging Face (accept the ImageNet terms, then
   `huggingface-cli login` on Oscar). It is ~1.2 TB in 4,096 shuffled shards with no
   per-concept download, so `scripts/fetch_imagenet21k.py` streams one shard at a time, keeps
   images of the 992 concepts until each has `--per-concept` images, and deletes the shard. It
   is resumable. Pilot: 100 images per concept, roughly 20% of the shards read (estimate).
3. The label mapping (`.cls` index â†’ timm's `imagenet22k_synsets.txt`) is unverified until
   `--inspect` is run on a real shard.

Images are taken in shard order, so a rerun keeps the same images.

### Natural Scenes Dataset (verified 2026-12-08)

- Bucket `s3://natural-scenes-dataset` can be read without an AWS account. NSD asks every user to
  submit its Data Access Agreement first.
- Images: `nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5`, 39.6 GB, dataset `imgBrick` of shape
  (73000, 425, 425, 3) uint8, indexed by `nsdId`.
- Image table: `nsddata/experiments/nsd/nsd_stim_info_merged.csv`, 11 MB, with columns including
  `cocoId`, `cropBox`, `nsdId` and `shared1000`.
- `scripts/fetch_nsd.py` selects the 1,000 `shared1000` images and reads only those over HTTP
  (~1 s per image, tested) into `data/nsd/shared1000/nsd{nsdId:05d}.png`, with a manifest.
- Yu et al. do not state how many NSD images they used, so 1,000 is our choice and must be
  reported. It is enough for K = 50 and K = 100, not for their K = 1000 brain-alignment analysis,
  which we do not reproduce.

### Reproducing Yu without their code

Yu et al. released no code (their repository `AbabababaSmart/dimension-alignment` is empty) and
do not state the layer, preprocessing, whether intrinsic dimension was computed before or after
their 300-component PCA, the NSD image count, or exact checkpoints. We therefore reproduce the
pattern, not exact numbers (a negative correlation at small K that weakens as K grows), and vary
these unknowns to report how much they matter.
