# Updates

Dated log of what changed, decisions with reasons, and open questions. Newest entry first.
Add an entry at the top after each change. Design decisions also go in the proposal or
`docs/data_requirements.md`, which stay the source of truth.

## 2026-12-19 — wung-josh — results run; duplicate feature vectors per model

**Summary:** All 74 results rows are computed and `results.csv` is sent. In the first run,
pooled local ID failed for 8 untrained ResNets because different images mapped to the same
feature vector. Only those 8 are rerun, after dropping duplicate vectors with the 6-decimal
rule.

### Changed
- Results run (Oscar): 95 images per concept, so 984 concepts x 95 = 93,480 images, the same
  images for every model (`results/selection.json`). This answers open question 2 of the
  2026-12-16 extraction entry. 241 duplicate images were removed first (reference model
  `resnet50.tv_in1k`). Concepts kept at each value: 100 → 867, 99 → 937, 98 → 959,
  95 → 984, 90 → 989.
- Check against Sorscher: `resnet50.tv_in1k` 1-shot 0.920, 5-shot 0.986 (paper: 92.0%, 98.6%).
- Pooled ID (all K) could not be computed for 8 untrained controls: `resnet34`, `resnet50`
  (s0, s1, s2), `resnet101`, `resnet152`, `resnext50_32x4d`, `wide_resnet50_2`
  (`.untrained_s*`). Cause, checked on `resnet50.untrained_s0`: two different images map to
  bit-identical feature vectors, so a nearest-neighbor distance is 0 and local ID is
  undefined. The images were de-duplicated on the trained ResNet-50, where the two differ.
- Decision: the duplicate-dropping rule (`features.drop_duplicates`: rows equal after
  rounding to 6 decimals, first copy kept) is applied only to those 8 untrained ResNets, before
  every measure (PR, ID and few-shot). The other 66 models keep their first-run rows; we
  assume they have no duplicate vectors, since their pooled ID ran without error.
- Why not every model: the rule rounds to a fixed 6 decimals, and untrained GoogLeNet's
  feature values are all below 5e-7, so every one of its vectors rounds to the same one (it
  would keep 1 image of 93,480). A check job that ran the rule over the other models was
  stopped at that point; the 25 models it reached before GoogLeNet have `n_dup = 0`, and
  `n_dup` is empty for the rest (not checked).
- `scripts/compute_results.py`: duplicate dropping is off by default; `--drop-duplicates`
  turns it on for a run, and `--redo-if-duplicates` reruns an existing row with it on if the
  model has duplicates (else only adds `n_dup = 0`). Column `n_dup` = images dropped;
  `n_images` stays the selected count (93,480) for every model, so a rerun model's measures
  use `n_images - n_dup`. The dropped image ids are stored in each row file.

### Still to do
1. Finish the rerun of the 8 on Oscar, check each dropped only a few images, combine, and send
   the updated `results.csv`. Only those 8 rows change.

## 2026-12-16 — ZacharyYW — primary analysis draft; family bootstrap; width control

**Summary:** A draft "Primary analysis" section in the proposal fixes what we test before
`results.csv` exists. Intervals now resample architecture families, and partial correlations
also control for log feature width. **The draft needs wung-josh's agreement before either of
us looks at the results.**

### Changed
- Proposal: new "Primary analysis" section (draft): trained models without CLIP, 5-shot
  accuracy, Spearman ρ, family-level bootstrap, hypotheses H1–H4 and comparisons C1–C4, partial
  correlations on top-1 and on top-1 + log width, and a gate (ResNet50 vs 98.6%, Figure 1E)
  before interpreting. Implementation-order table brought up to date.
- `fsdim.analysis`: bootstraps take `groups` (resample whole families); partial correlations
  and `predictor_table` take several controls; `predictor_table`/`compare_predictors` take
  `cluster`. Every statistic is now computed from resample weights, tested equal to computing
  on the repeated models. 7 new tests.
- `notebooks/step10_results.ipynb`: section 1 computes exactly the primary analysis and writes
  `primary.csv` and `primary_comparisons.csv`; it also prints the model-level vs family-level
  interval widths. Later sections use family-level intervals and the log-width control.

### Open — needs an answer
1. Agree on (or change) the primary analysis, especially: per-concept ID at K = 20 instead of
   50 (at most 100 images per concept), Spearman instead of Pearson, and CLIP excluded.
2. The 11 families come from the inventory's `family` column, where Wide ResNet, ResNeXt and
   ResNet are separate families and DeiT is grouped with ViT. Is that the grouping we want?

## 2026-12-16 — ZacharyYW — analysis code, tests, results notebook

**Summary:** `src/fsdim/analysis.py` is implemented, the few-shot, feature and script code has
unit tests (121 tests pass), and `notebooks/step10_results.ipynb` turns `results.csv` into
figures and tables. Ready for the real `results.csv`.

### Changed
- `src/fsdim/analysis.py`: `load_results` (reads `results.csv`), `model_mask` (trained /
  untrained, with or without CLIP; the pixel floor is never included), `corr`,
  `bootstrap_corr`, `paired_corr_difference` (optionally on |r|, since PR and ID are expected
  to have opposite signs), `partial_corr`, `bootstrap_partial_corr`, `permutation_pvalue`,
  `predictor_table`, `compare_predictors`. Bootstraps resample models; rows with a missing
  value are dropped per statistic and the count used is reported.
- `fsdim.synthetic.demo_results`: a fake table with `results.csv`'s columns and built-in
  structure, for tests and for running the notebook before real results exist.
- Tests: `tests/test_fewshot.py` (the 3b list in `docs/step3_plan.md`, including exact parity
  with Sorscher's `mshot_err`), `tests/test_analysis.py`, `tests/test_features_models.py`
  (needs the features extra; checks every inventory width on the meta device, untrained seeding,
  pixel and model extraction, no downloads), `tests/test_scripts_pipeline.py` (both scripts;
  runs select -> rows -> `results.csv` on fake features and reads it back with
  `fsdim.analysis`).
- `notebooks/step10_results.ipynb`: reads `$FSDIM_DATA/results/results.csv` (or
  `$FSDIM_RESULTS`); without it, uses the demo table and stamps every figure "DEMO DATA".
  Figures F1 (top-1 vs 5-shot, Sorscher Fig. 1E), F2 (four quantities vs 5-shot), F3 (forest
  plot, plain and partial on top-1), F4 (r vs K), F5 (paired |r| differences), F6 (correlations
  among measures), F7 (accuracy vs m, and r vs m). Tables `predictor_table.csv` and
  `paired_comparisons.csv`. All in `results/step10/`.

### Open — needs an answer
1. The notebook uses 10,000 bootstrap resamples and 9,999 permutations, seed 0. Fine?
2. The step 3 behavior studies (F1–F3 in `docs/step3_plan.md`) and `docs/step3_fewshot.md`
   are still not written; only the 3b unit tests are done.
3. CLIP's widths are blank in `docs/model_inventory.csv`: the image embeddings are 1024
   (`resnet50_clip.openai`) and 512 (`vit_base_patch32_clip_224.openai`), checked with timm.

## 2026-12-16 — wung-josh — extraction done; results script; pixel floor

**Summary:** Features for all 73 models (39 trained, 34 untrained) are extracted.
`scripts/compute_results.py` turns them into one results row per model, and a raw-pixel
accuracy floor is added.

### Changed
- Extraction: 989 concepts x 100 images = 98,900 images per model, the same images in the same
  order for every model. 3 concepts had fewer than 100 images and are dropped (n03396997,
  n03366464, n04156814). Pretrained GoogLeNet loading fixed (`src/fsdim/features.py`).
- `scripts/compute_results.py` (new): removes duplicate images and fixes the images per concept
  once for all models (`--select`), then per model computes participation ratio and local
  intrinsic dimension, per concept and pooled, at the K values in the proposal, and m-shot
  accuracy at m = 1, 2, 3, 5, 10 with 5 episodes per pair (Sorscher's notebook values).
  `--combine` writes `results/results.csv`. The column list is in the script's docstring.
- `src/fsdim/fewshot.py`: `pairwise_error_matrix` takes an optional `rows` argument so the pairs
  can be split across processes; the result is unchanged.
- Pixel floor: `pixels` row in `docs/model_inventory.csv` (`paper` = floor): 32x32 RGB in
  [0, 1], flattened (3,072 values), no network. Extracted with
  `scripts/extract_features.py --models pixels`. It is an accuracy floor only (proposal,
  "Rethink the pixel floor"), so it is excluded from the across-model correlations; the
  `floor` column in `results.csv` marks it.

### Open — needs an answer
1. CLIP has no ImageNet-1k top-1 in the inventory, because it is not trained on ImageNet labels.
   The partial correlation controlling for ImageNet-1k accuracy therefore drops the two CLIP
   models unless a number is chosen for them (for example, CLIP's published zero-shot
   ImageNet accuracy). Which number, if any?
2. Images per concept after duplicate removal: `compute_results.py --select` prints how many
   concepts survive at each value; the value used is recorded in `results/selection.json`.

## 2026-12-10 — wung-josh — untrained controls

**Summary:** Untrained (randomly initialized) copies of every distinct architecture are added as
controls, and `resmlp_big_24` is dropped.

### Changed
- `docs/model_inventory.csv`: 34 untrained rows (`paper` = control): one per distinct
  architecture (30), seed 0, plus seeds 1 and 2 for resnet50 and vit_base_patch16_224. DeiT and
  AugReg ViT share architectures, as do the ResNet tv/A1/SimCLR rows, so each gets one control.
  Untrained versions of the 5 pilot architectures are marked pilot. Table is now 39 trained + 34
  untrained = 73 rows.
- `resmlp_big_24_224.fb_in1k` removed: about a quarter of all extraction compute (~100 GFLOPs
  per image) for one extra data point.
- Proposal: "Untrained controls" added to the design; step 10 repeats the correlation within the
  controls. Controls are analyzed separately, not pooled with trained models, since pooling would
  inflate the correlation through the large accuracy gap.

- Proposal: "Rethink the pixel floor" marked decided: pixels stay as an accuracy floor only; the
  untrained controls are the across-model floor.
- Proposal byline: @Joshua W added after @Zachary Y.

### Open — needs an answer
1. Untrained CLIP is not included until the CLIP variant is chosen.


**Summary:** `docs/model_inventory.csv` lists 40 candidate models, all ImageNet-1k-trained, with
exact weights, penultimate feature width and published ImageNet-1k top-1. 5 are marked as the pilot.

### Changed
- `docs/model_inventory.csv` (new). Accuracies: timm's `results-imagenet.csv` at commit b8ad33f
  (224 px); AlexNet from torchvision's published weights. Widths checked with timm.
- Families: ResNet 18–152 (torchvision weights as in Sorscher's code, and timm A1 weights), VGG
  11–19, AlexNet, and the other ImageNet-1k networks in Sorscher's Fig. 1 (Wide ResNet50,
  ResNeXt50, DenseNet161, MobileNet v2, GoogLeNet), ConvNeXt atto–large, DeiT and AugReg ViT (ImageNet-1k only), ResMLP 12–big.
- Pilot: alexnet, resnet50.tv_in1k, vgg16.tv_in1k, convnext_tiny.fb_in1k,
  vit_base_patch16_224.augreg_in1k.
- `docs/data_requirements.md`: storage is Oscar scratch (course staff confirmed it is fine for
  a project under two weeks); no shared folder. Images downloaded once; features shared via Drive.

### Open — needs an answer
1. SimCLR (decided): Google's official SimCLR v1 ResNet-50 (1x), converted to PyTorch with
   github.com/tonylins/simclr-converter (69.1% top-1; 68.9% after conversion).
2. CLIP (decided): included, as in Sorscher's Fig. 1. Report every result with and without CLIP,
   since its training data cannot be checked for the held-out concepts. Still open: which CLIP
   variant (e.g. RN50 or ViT-B/32).
3. Layer: the CSV assumes the penultimate layer, as in Sorscher's code. Agreed for features.py?

## 2026-12-08 — wung-josh — data setup (commit d810c72) and this log

**Summary:** Data scripts added; held-out concept set and model choice changed. Four questions
need an answer from ZacharyYW (see "Open").

### Changed
- `scripts/check_concepts.py`: compares Sorscher's 1,000 evaluation concepts with timm class
  lists (pinned commit). Output: `data/heldout_concepts.npy` (992 ids).
- `scripts/fetch_nsd.py`: reads only the 1,000 `shared1000` images over HTTP from the public NSD
  bucket, without downloading the 39.6 GB file.
- `scripts/fetch_imagenet21k.py`: streams `timm/imagenet-22k-wds` shards one at a time and keeps
  only the held-out concepts, up to `--per-concept` images each. Resumable.
- `tests/test_fetch_scripts.py`: tests on fake shards and a fake HDF5 file.
- `slurm/template.sbatch`: placeholders only; filled-in `slurm/*.local.sbatch` and `slurm/logs/`
  are git-ignored.
- Optional `data` dependency group (`uv sync --extra data`).
- Proposal and `docs/data_requirements.md` updated; README and CLAUDE.md list the data commands.
- This log, `AGENTS.md`, and git rules in `CLAUDE.md` (branch `docs-updates`).
- `docs/data_requirements.md`: fallback if there is no shared Oscar folder (images stay in
  wung-josh's Oscar space, features shared through Drive), and how a lab copy of ImageNet
  would be used (select concept folders by wnid; a selection script is still to be written).

### Decisions (and why)
- Drop the 8 evaluation concepts that are ImageNet-1k classes, leaving 992. They are not held out
  for ImageNet-1k-trained models.
- Few-shot models are ImageNet-1k-trained only. 993 of the 1,000 concepts are ImageNet-12k classes
  and all 1,000 are ImageNet-22k classes, so 12k- and 22k-pretrained models have seen them.
- Use the ImageNet Fall 2011 release. It has all 1,000 concepts; Winter 2021 has at least 993,
  with 7 unconfirmed.
- NSD: the 1,000 `shared1000` images. Yu et al. do not state their image count.
- Yu et al. released no code, so we reproduce their pattern, not exact numbers.

### Verified vs not
- Verified: concept check; NSD remote read on 3 real images; all 27 tests pass.
- Not verified: the ImageNet label mapping (`.cls` index to wnid) until
  `fetch_imagenet21k.py --inspect` runs on a real shard.

### Open — needs an answer
1. CLIP is in Sorscher's model set but trained on web data that cannot be checked against class
   lists. Report it separately or drop it? (Proposal, "Keep concepts truly held out".)
2. Step order: `docs/data_requirements.md` puts the Yu reproduction "after Gate C", which the
   proposal does not define. Which order is current?
3. Backup concept dataset (e.g. THINGS) if the ImageNet-21k images are late: acceptable?
4. `FeatureSet.image_ids`: `nsd02950` for NSD and `<wnid>/<key>` for ImageNet. Does that work
   for `features.py`?

### Next
- A shared Oscar project folder for both of us (ask course staff, then CCV). Not required:
  see the fallback in `docs/data_requirements.md`.
- ImageNet-21k access (ask course staff first; otherwise Hugging Face on Oscar).
