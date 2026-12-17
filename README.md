# cpsy1291-final

Dimensionality measures and few-shot concept learning. See [the proposal](docs/Dimensionality%20measures%20and%20few-shot%20learning%20study%20proposal.md) and
[docs/data_requirements.md](docs/data_requirements.md).

Latest status, decisions and open questions: [docs/updates.md](docs/updates.md) (newest first).

## Setup

```bash
uv sync                       # analysis env (CPU)
uv sync --extra features      # + torch/timm for feature extraction
./scripts/fetch_reference.sh  # Sorscher's reference code + 1000-concept list (git-ignored)
uv run nbstripout --install  # once per clone: strip notebook outputs on commit
uv run pytest
uv run pytest --nbmake notebooks/
```

Data (run on Oscar; see docs/data_requirements.md for access and the full plan):

```bash
uv sync --extra data                                  # packages for the fetch scripts
uv run python scripts/check_concepts.py               # held-out concept check -> data/heldout_concepts.npy
uv run python scripts/fetch_nsd.py                    # NSD shared1000 images (after the NSD access form)
uv run python scripts/fetch_imagenet21k.py --inspect  # check one Hugging Face shard first
uv run python scripts/fetch_imagenet21k.py --per-concept 100
```

Data goes to `$FSDIM_DATA` if set, otherwise `data/`. Batch jobs: copy `slurm/template.sbatch`
to `slurm/<name>.local.sbatch` (git-ignored) and fill in the placeholders.

## Layout

- `src/fsdim/synthetic.py`: point clouds of known dimension for testing
- `src/fsdim/concepts.py`: concept lists, sorted and seeded image selection
- `src/fsdim/features.py`: `FeatureSet` files, the boundary between extraction and analysis
- `src/fsdim/dimension.py`: participation ratio and MLE intrinsic dimension (stubs, step 2)
- `src/fsdim/fewshot.py`: m-shot prototype learning (stubs, step 3)
- `src/fsdim/analysis.py`: across-model correlations: bootstrap intervals, partial and paired
  comparisons, reading `results.csv`
- `notebooks/step10_results.ipynb`: figures and tables from `results.csv` (demo data if absent)
- `notebooks/`: behavior studies and figures (outputs stripped on commit)
- `tests/reference_impl.py`: transcriptions of Sorscher's functions for parity tests
- `scripts/check_concepts.py`: which evaluation concepts are truly held out
- `scripts/fetch_nsd.py`: NSD shared1000 images, read remotely without the 39.6 GB file
- `scripts/fetch_imagenet21k.py`: stream ImageNet-22k shards, keep only the held-out concepts
- `slurm/template.sbatch`: generic Oscar job file with placeholders (no personal info)
