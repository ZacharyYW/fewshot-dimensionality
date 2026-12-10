# CLAUDE.md

Course final project (CPSY 1291): which definition of representational dimensionality best
predicts few-shot concept learning across vision models.

## Project context lives in `docs/`

Read these before planning or changing anything:

- `docs/Dimensionality measures and few-shot learning study proposal.md`: motivation, research
  questions, the four dimensionality quantities, the step-by-step plan, and open decisions.
- `docs/data_requirements.md`: what can be built without images or a GPU, what needs which data,
  and which design decisions the data-free work should settle.
- `docs/updates.md`: dated log of what changed, decisions with reasons, and open questions that
  need an answer. Read the newest entry first.
- `docs/step<N>_plan.md`: detailed plan for a step (tasks, tests, checkpoint).
- `docs/step<N>_*.md` results docs: findings and recommendations at each checkpoint.
- The proposal's "Implementation order" table tracks which build step is current, and its
  "Decided changes" section lists design decisions already made. Don't re-open those without
  new evidence.

Keep `docs/` as the source of truth. When a design decision is made or a plan step finishes,
update the relevant doc rather than recording it only in code or chat.

## Git rules

- Work on a branch, not `main`; merge into `main` through a pull request.
- `git pull origin main` into your branch before starting and before merging.
- Never force-push and never rewrite history on `main`.
- On a merge conflict, keep both sides' content unless they truly contradict; if unsure, stop
  and ask.
- After a change, add an entry to the top of `docs/updates.md`.

## Commands

```bash
uv sync                       # CPU analysis environment
uv sync --extra features      # adds torch/torchvision/timm for feature extraction
./scripts/fetch_reference.sh  # Sorscher's code -> reference/sorscher/, concept list -> data/
uv run pytest                 # unit tests; markers needs_data / needs_gpu for data-dependent tests
uv run pytest --nbmake notebooks/  # run every notebook from a clean kernel
uv run nbstripout --install   # once per clone: strip notebook outputs on commit
uv sync --extra data          # packages for scripts/check_concepts.py, fetch_nsd.py, fetch_imagenet21k.py
```

## Code conventions

- `src/fsdim/features.py` is the boundary: extraction writes `FeatureSet` `.npz` files; every
  analysis reads only those. Analysis code must be testable on `fsdim.synthetic` data.
- Every random choice takes an explicit seed; file lists are sorted. Record layer, weights,
  preprocessing and projection seed in `FeatureSet.meta`.
- New estimators get unit tests on synthetic data of known dimension before use on real features.
- Split by purpose: reusable code lives in `src/fsdim/` and its unit tests in `tests/` (pytest);
  exploratory studies and figures live in `notebooks/`. Notebooks import from `fsdim` and never
  redefine its functions. Each notebook ends its sections with `assert` cells for the
  expectations it relies on; these supplement the pytest suite, never replace it.
- Notebooks must run from a clean kernel (`pytest --nbmake`). Commit them without outputs;
  figures go to `results/`.
- Each plan step ends at a gate (see the proposal and data requirements doc). Stop and report
  at a gate instead of continuing to the next step.
- Never commit filled-in Slurm job files (`slurm/*.local.sbatch`) or anything with personal
  usernames, paths, accounts or tokens; only `slurm/template.sbatch` is committed.
- Never commit `data/`, `features/`, `results/` or `reference/sorscher/`. Sorscher's repo has no
  license: compare against it through `tests/reference_impl.py`, don't copy it in.

## Verified facts not stated in the proposal

- Sorscher's `generalization_error.py` crashes as written (`m` used before definition) and
  defaults to 1-shot. Its default `mshot_err_fast` reuses training examples as test examples;
  `mshot_err` is the exact version. Participation ratio there is `Dsvds` in
  `Embeddings.ipynb`. The repo has no code for Figure 1E.
- Yu et al. (2026) use K = 50 for the ImageNet-generalization result (K = 100 elsewhere,
  K = 1000 for brain alignment), the 1/(K-1) Levina–Bickel estimator, and arithmetic mean over
  points. They give no code, layer, NSD image count, or duplicate handling.
