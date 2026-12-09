# Updates

Dated log of what changed, decisions with reasons, and open questions. Newest entry first.
Add an entry at the top after each change. Design decisions also go in the proposal or
`docs/data_requirements.md`, which stay the source of truth.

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
