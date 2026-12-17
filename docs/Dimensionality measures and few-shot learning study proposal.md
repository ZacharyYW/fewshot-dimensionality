# Dimensionality measures and few-shot learning: study proposal

Dec 8, 2026 · @Zachary Y · @Joshua W

## Motivation

We ask which definition of representational dimensionality best predicts few-shot concept learning, using measures that can be compared across models and brains.

- [Sorscher et al. (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9618072) measure each concept manifold's dimensionality with a participation ratio. Higher values help few-shot learning, while the paper notes that low dimensionality favors recognizing familiar objects. They also report that ImageNet-1k accuracy tracks few-shot accuracy on novel concepts across networks (r = 0.92).
- [Yu et al. (2026)](https://arxiv.org/html/2601.22722v1) find that lower local intrinsic dimension predicts better model–model alignment, model–brain alignment and ImageNet-1k performance. The relation weakens at larger neighborhood scales and may even change sign.

The two results point in different directions for "dimensionality": higher is better for Sorscher's measure, lower is better for Yu's. They measure different things on different tasks, so this is not yet a contradiction. Testing both on the same task shows whether it is one.

## Research questions and hypotheses

The main question is which dimensionality measures best predict few-shot accuracy on Sorscher's task.

1. **Does local intrinsic dimension predict few-shot accuracy?** Hypothesis: lower local intrinsic dimension goes with higher accuracy, extending Yu's generalization result.
2. **Which predicts better, intrinsic dimension or participation ratio?** We compare direction and strength on the same models and concepts. Sorscher's theory predicts that higher per-concept participation ratio helps.
3. **Does the scope of the measurement matter?** For each measure, we compare computing it per concept and then averaging with computing it once on all examples pooled. Prediction from synthetic data (`docs/step2_estimators.md`, S4): pooled participation ratio falls as concepts become more separable while per-concept participation ratio does not, so pooled participation ratio may correlate *negatively* with few-shot accuracy even where per-concept participation ratio correlates positively. Pooled intrinsic dimension at small K should mostly track per-concept intrinsic dimension.

## Dimensionality measures

Crossing two measures with two scopes gives four quantities.

| Measure | Per concept, then averaged | Pooled over all examples |
| --- | --- | --- |
| Participation ratio (linear spread of variance) | Sorscher's concept dimensionality | The course's participation ratio |
| Intrinsic dimension (nearest-neighbor maximum likelihood) | Neighbors drawn only from the same concept | Neighbors drawn from any concept, as in Yu |

Participation ratio, where λ are the eigenvalues of the covariance of the chosen set of examples:

```latex
D_{PR} = \frac{\left(\sum_i \lambda_i\right)^2}{\sum_i \lambda_i^2}
```

Local intrinsic dimension at point x with K neighbors, where T\_j is the distance to the j-th neighbor. It is then averaged over points:

```latex
\hat{m}_K(x) = \left[\frac{1}{K-1}\sum_{j=1}^{K-1}\log\frac{T_K(x)}{T_j(x)}\right]^{-1}
```

"Local" (the size of K) and "per concept" (which points may be neighbors) are separate choices. Yu uses K = 50 for the ImageNet-generalization result, K = 100 for their scale analysis and K = 1000 for brain alignment.

## Design

Each model is scored on four dimensionality quantities and on few-shot accuracy, and we then compare how well each quantity predicts accuracy.

- **Models:** those used in both papers. Sorscher's include ResNet50, AlexNet, VGG, SimCLR and CLIP. Yu's include ConvNeXt, ViT, ResNet and ResMLP families. For the few-shot study, only ImageNet-1k-trained models (see the held-out decision below).
- **Concepts:** held-out concepts as in Sorscher, who used 1,000 ImageNet-21k concepts. 8 of them are ImageNet-1k classes, so we use the other 992 (`scripts/check_concepts.py`). If compute requires, we use a smaller random subset.
- **Task:** 5-shot prototype learning between pairs of concepts. Each test image is assigned to the nearer class mean.
- **Analysis:** correlate each quantity with 5-shot accuracy across models, and compare predictive strength. We also recompute the recognition accuracy versus few-shot accuracy correlation.
- **Baseline floor:** the same metrics computed on raw pixels.
- **Untrained controls:** a randomly initialized copy of every distinct architecture in the model set (30, listed in `docs/model_inventory.csv`), each with a recorded seed, plus two extra seeds for ResNet50 and ViT-B/16 to measure variation from initialization alone. They are analyzed separately from the trained models, not pooled with them: if a measure predicts few-shot accuracy among untrained networks too, the relation reflects architecture rather than learning. Sorscher used one untrained ResNet50 as a floor.

## What each outcome would mean

The study is informative even if the expected result holds, because the comparison between measures goes beyond it.

| Outcome | Interpretation |
| --- | --- |
| Lower local intrinsic dimension predicts higher accuracy | The expected result. The contribution is then how it compares with participation ratio and across scopes. |
| No relation, or higher dimension predicts higher accuracy | Yu's generalization result does not carry over to few-shot learning, which would change our expectation. |
| One measure predicts clearly better | The definition of dimensionality matters for this task. |
| Per-concept and pooled versions disagree | Within-concept and whole-dataset geometry should not be reported interchangeably. |

A likely reviewer critique is that the first outcome is predictable from prior work. Research questions 2 and 3 are our answer to it.

## Primary analysis

**Status: DRAFT, to be agreed by both of us before we look at `results.csv`.** Fixing it before seeing the data matters because the results table supports well over 100 correlations (9 dimensionality columns × 3 model groups × 2 correlation methods × 5 values of m, plus partial correlations) from about 37 models, so some will look significant by chance. Only what is listed here is reported as a test of our hypotheses; everything else is labeled exploratory. `notebooks/step10_results.ipynb` section 1 computes exactly this.

**Models.** Trained models without CLIP: 37 models in 11 architecture families (inventory `family` column). CLIP is excluded from the primary analysis because its training data cannot be checked against the held-out concepts and it has no ImageNet-1k top-1 for the partial correlation; results with CLIP are reported as a robustness check. Untrained controls and the pixel floor are not part of it.

**Outcome.** 5-shot prototype accuracy (`acc_m5`): 1 minus the mean error over all ordered pairs of the selected concepts, exact routine (training images never scored), 5 episodes per pair.

**Predictors (the four quantities).**

| Quantity | Column | Note |
| --- | --- | --- |
| Participation ratio, per concept | `pr_concept` | |
| Participation ratio, pooled | `pr_pooled` | |
| Intrinsic dimension, per concept | `id_concept_k20` | K = 20, not 50: see below |
| Intrinsic dimension, pooled | `id_pooled_k50` | K = 50, Yu's value |

Per-concept K changes from 50 to 20 because extraction kept at most 100 images per concept (`docs/updates.md`, Dec 16), not the ~500 assumed when K = 50 was chosen. At K = 50 each point's neighborhood would be half of its concept, which is no longer local and is where the estimator's sample-size bias is largest (`docs/step2_estimators.md`, S2). The other K values are exploratory.

**Statistic.** Spearman ρ across models, because with ~37 models one unusual network (e.g. AlexNet) can drive a Pearson r. The Figure 1E replication uses Pearson r to compare with Sorscher's 0.92.

**Uncertainty.** 95% percentile bootstrap that resamples whole architecture families, not models (10,000 resamples, seed 0). Models in a family (ResNet18–152, ConvNeXt atto–large) share most of their design, so treating them as independent would make intervals too narrow. Permutation p-values assume independent models and are secondary.

**Hypotheses and decision rules.** A quantity *predicts* accuracy if its 95% interval excludes 0.

| | Hypothesis | Test |
| --- | --- | --- |
| H1 (RQ1) | Lower pooled ID goes with higher accuracy | ρ(`id_pooled_k50`, acc) < 0 |
| H2 (Sorscher) | Higher per-concept PR goes with higher accuracy | ρ(`pr_concept`, acc) > 0 |
| H3 (RQ3, step 2 S4) | Pooled PR goes with *lower* accuracy | ρ(`pr_pooled`, acc) < 0 |
| H4 (RQ1, per concept) | Lower per-concept ID goes with higher accuracy | ρ(`id_concept_k20`, acc) < 0 |
| C1 (RQ2) | PR vs ID, per concept | paired family bootstrap of \|ρ(`pr_concept`)\| − \|ρ(`id_concept_k20`)\| |
| C2 (RQ2) | PR vs ID, pooled | \|ρ(`pr_pooled`)\| − \|ρ(`id_pooled_k50`)\| |
| C3 (RQ3) | Scope, PR | \|ρ(`pr_concept`)\| − \|ρ(`pr_pooled`)\|, and whether the signs differ |
| C4 (RQ3) | Scope, ID | \|ρ(`id_concept_k20`)\| − \|ρ(`id_pooled_k50`)\| |

Comparisons C1–C4 are two-sided and use strength (\|ρ\|), since the expected signs differ. One measure "predicts better" only if the paired interval excludes 0; otherwise we report that the data cannot tell them apart. With 11 families we expect intervals of roughly ±0.2–0.3, so a null comparison is a likely and reportable outcome. No correction for multiple comparisons across these eight; everything outside them is exploratory.

**Beyond model quality and width.** For each quantity, report the partial ρ controlling for ImageNet-1k top-1, and controlling for top-1 and log feature width together (widths range from 192 to 4,096, and pooled PR is capped by width). A quantity predicts accuracy *beyond model quality* only if the partial interval also excludes 0.

**Check before interpreting (gate).** (a) ResNet50 (`resnet50.tv_in1k`) 5-shot accuracy close to, and somewhat below, Sorscher's 98.6%: below because our exact routine never scores training images. (b) Figure 1E: positive Pearson r between top-1 and 5-shot accuracy, compared with their 0.92. If either fails badly, we debug before reporting anything else.

**Exploratory (labeled as such).** Other K values; m = 1, 2, 3, 10; Pearson versions; with CLIP; untrained controls (partial on log width only); within-model analysis across concepts.

## Step-by-step plan

We replicate first, then change one thing at a time. Each step ends with a check to pass before moving on.

### Implementation order

The phases below are the overall roadmap. We build them in this order, starting with the work that needs no data (see `docs/data_requirements.md`). Each step has a plan doc and, once finished, a results doc in `docs/`.

| Build step | Content | Roadmap steps | Docs | Status |
| --- | --- | --- | --- | --- |
| 0 | Data and GPU access | 1 | `data_requirements.md` | In progress |
| 1 | Repo skeleton and feature-file format | 5 | `README.md` | Done |
| 2 | Dimensionality estimators, tests, behavior studies | 6, estimator part of 4 | `step2_plan.md`, `step2_estimators.md` | Done, accepted Dec 8 |
| 3 | Few-shot prototype learning, tests, behavior studies | 2 (code) | `step3_plan.md` | Code and unit tests done; behavior studies not done |
| 4 | Feature extraction (all 73 models + pixel floor) | 1 | `updates.md` (Dec 16) | Done |
| 5 | Reproduce 5-shot accuracy (full concept set) | 2 | "Primary analysis", gate | Results expected Dec 17 |
| 6 | Four quantities on real features; reproduce Figure 1E | 3, 6 | `step10_results.ipynb` | Results expected Dec 17 |
| 10 | Full run and comparison | 10 | "Primary analysis", `step10_results.ipynb` | Analysis code ready; results expected Dec 17 |

### Phase 1: Replicate

1. **Set up Sorscher's code.** Run [their repository](https://github.com/bsorsch/geometry-fewshot-learning), starting with `Embeddings.ipynb`, `embeddings.py` and `generalization_error.py` (chosen by filename; the README is empty). Get GPU access on Oscar and the ImageNet-21k images for the 992 concepts (see `docs/data_requirements.md`). These images are the main data bottleneck: every research question needs them. *Check:* one ResNet50 runs end to end on a few concepts.
2. **Reproduce 5-shot accuracy.** Use ResNet50 on a small set of their novel concepts (`evaluation_class_wnids.npy` appears to list them). *Check:* accuracy is near the reported 98.6%, allowing for the subset.
3. **Reproduce Figure 1E.** Plot ImageNet-1k accuracy against few-shot accuracy across their networks. *Check:* a strong positive correlation (reported r = 0.92).
4. **Reproduce Yu's Figure 4A and the generalization part of 4C.** Plot intrinsic dimension against K, then its correlation with ImageNet-1k performance across K. Use Natural Scenes Dataset images, as they did. They released no code (their repository is empty), so we write the estimator ourselves and test it on synthetic data of known dimension. *Check:* a negative correlation at small K that weakens as K grows.

### Phase 2: Build one shared pipeline

5. **Separate feature extraction from analysis.** Save each model's features once, then run every metric from the saved files. Record layer, preprocessing and any random projection (Sorscher projects to 2,048 dimensions). *Check:* steps 2 and 3 give the same numbers through the new pipeline.
6. **Add the four dimensionality quantities.** Participation ratio and intrinsic dimension, each per concept and pooled. *Check:* the per-concept participation ratio matches Sorscher's code.

### Phase 3: Move to our questions

7. **Switch intrinsic dimension to the concept images.** Compare it with the values from step 4. *Check:* we know whether model rankings change with the image set.
8. **Add Yu's models.** Only their ImageNet-1k-trained versions (held-out decision below). *Check:* every model has a documented training set and layer.
9. **Pilot.** Use a few models and a concept subset. *Check:* estimates are stable across two random subsets, and compute for the full run is known.
10. **Full run and comparison.** Correlate each quantity with 5-shot accuracy across models, with uncertainty intervals, and add the baseline floor. Repeat the correlation within the untrained controls.

## Roles

We share study design and code setup. We will assign specific roles once the work is clearer.

## Decided changes

Accepted Dec 8, 2026, from the step 2 results (`docs/step2_estimators.md`; S1–S4 are the synthetic studies there). These are part of the design.

- [x] **Match sample sizes within each scope, not across scopes.** Hold the number of points and K fixed across models within each scope. Do not subsample the pooled set to one concept's size: that is harmless for participation ratio but changes what intrinsic dimension measures, because neighbors then span concepts (S4). Intrinsic dimension rises 40% from 500 to 5,000 points, participation ratio 5% (S2), so absolute values are not compared across scopes, only each scope's correlation with accuracy across models.
- [x] **Exactly P images per concept.** After removing duplicate images, subsample every concept to exactly P (e.g. 500) and drop concepts with fewer, since intrinsic dimension depends on the number of points (S2).
- [x] **Vary K.** Sweep K ∈ {10, 20, 50, 100} pooled and K ∈ {10, 20, 50} per concept (K must stay below P). K = 50 is primary, matching Yu's ImageNet-generalization result.
- [x] **Estimator convention.** Report Yu's uncorrected estimator (1/(K−1)) as primary; it does not change rankings at a fixed K. Use the K−2 correction only when comparing values across different K (S1).
- [x] **No random projection for dimensionality measures.** Compute both measures on unprojected features. Projection to 2,048 dims lowers participation ratio by about PR·M/(M + PR + 1) and intrinsic dimension by ~6% (S3). If storage forces projection, project every model, including narrow ones, to one width. Revisit once real participation-ratio values are known.

## Proposed changes to decide on

None of these is part of the design above yet.

- [x] **Keep concepts truly held out.** Decided: drop the 8 evaluation concepts that are ImageNet-1k classes (992 remain) and use only ImageNet-1k-trained models. The class-list check found that 993 of the 1,000 concepts are ImageNet-12k classes and all 1,000 are ImageNet-22k classes, so 12k- and 22k-pretrained models have seen nearly all of them, and only 7 concepts are unseen by every model. CLIP (in Sorscher's set) is included even though its web training data cannot be checked against class lists; every result is reported with and without it. LAION models: still open.
- [ ] **Backup if the ImageNet-21k images are not available in time.** Run the few-shot task on another concept dataset that can be downloaded directly (e.g. THINGS), reported as a departure from Sorscher. Steps 1–3 would then no longer be a replication.
- [x] **Rethink the pixel floor.** Decided: keep raw pixels only as an accuracy floor and for comparisons across concepts, since pixel metrics do not change from model to model and cannot be correlated across models. The across-model floor is the untrained controls in the design above.
- [ ] **Size the subset with a pilot.** For example, 100 concepts at 500 images each is 50,000 images per model, a tenth of the full set. Step 3 measures the few-shot compute cost that this depends on.
- [ ] **Control for model quality.** Report partial correlations controlling for ImageNet-1k accuracy, since better models may score better on every measure. Draft in "Primary analysis": also control for log feature width.
- [ ] **Number of models.** The across-model correlation has one data point per model. A power simulation should check how many models are needed to tell two measures apart, or whether to add a within-model analysis across concept pairs.

## Open questions

- [ ] Step order: `docs/data_requirements.md` places the Yu reproduction (step 4) after "Gate C", which this proposal does not define. Which order is current?
- [ ] Is a brain comparison part of this study or a later one? Sorscher used macaque IT and V4 responses to 64 synthetic concepts. Yu used human fMRI from the Natural Scenes Dataset.
