# cpsy1291-final

Dimensionality measures and few-shot concept learning. See [the proposal](docs/Dimensionality%20measures%20and%20few-shot%20learning%20study%20proposal.md) and
[docs/data_requirements.md](docs/data_requirements.md).

## Setup

```bash
uv sync                       # analysis env (CPU)
uv sync --extra features      # + torch/timm for feature extraction
./scripts/fetch_reference.sh  # Sorscher's reference code + 1000-concept list (git-ignored)
uv run nbstripout --install  # once per clone: strip notebook outputs on commit
uv run pytest
uv run pytest --nbmake notebooks/
```

## Layout

- `src/fsdim/synthetic.py`: point clouds of known dimension for testing
- `src/fsdim/concepts.py`: concept lists, sorted and seeded image selection
- `src/fsdim/features.py`: `FeatureSet` files, the boundary between extraction and analysis
- `src/fsdim/dimension.py`: participation ratio and MLE intrinsic dimension (stubs, step 2)
- `src/fsdim/fewshot.py`: m-shot prototype learning (stubs, step 3)
- `src/fsdim/analysis.py`: across-model correlations (stubs, step 6)
- `notebooks/`: behavior studies and figures (outputs stripped on commit)
- `tests/reference_impl.py`: transcriptions of Sorscher's functions for parity tests
