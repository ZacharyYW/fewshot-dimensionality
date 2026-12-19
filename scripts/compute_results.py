"""Compute the dimensionality measures and few-shot accuracies for each model's saved features.

Reads the FeatureSet files written by scripts/extract_features.py. No model is run: everything
here is arithmetic on saved feature vectors, on CPUs.

Three steps, run in this order:

1. Choose the images (once, for all models):
       uv run python scripts/compute_results.py --select
   prints how many duplicate images there are and how many concepts keep each number of images.
       uv run python scripts/compute_results.py --select --per-concept 100
   then saves the choice to results/selection.json. Duplicate images (identical feature vectors
   in the reference model) are removed, every concept is subsampled to exactly --per-concept
   images, and concepts with fewer are dropped. Every model then uses exactly these images.

2. One results row per model (the slow step; models can run in separate jobs):
       uv run python scripts/compute_results.py --models resnet50.tv_in1k --workers 16
   Few-shot accuracy at each m (default 1 2 3 5 10, 5 episodes per pair, all concept pairs),
   participation ratio per concept and pooled, and local intrinsic dimension per concept
   (K = 10, 20, 50) and pooled (K = 10, 20, 50, 100). A model whose row exists is skipped.
   Duplicate feature vectors within a model are kept by default. With --drop-duplicates, a
   model first drops images whose feature vector duplicates an earlier image's in that model
   (see drop_model_duplicates) and every measure uses the rest. This was used only for the 8
   untrained ResNets whose pooled ID failed on duplicate vectors, rerun on their existing rows:
       uv run python scripts/compute_results.py --models resnet50.untrained_s0 --redo-if-duplicates
   The rule rounds to 6 decimals, so it is not safe for every model: untrained GoogLeNet's
   features are so small that all of its vectors round to the same one.

3. Combine the rows into one table:
       uv run python scripts/compute_results.py --combine

Output (git-ignored), under $FSDIM_DATA or <repo>/data:
    results/selection.json            images used by every model
    results/rows/<model>.json         one model's numbers, settings and timings
    results/errors/<model>.npz        pairwise error matrix for each m (float32)
    results/per_concept/<model>.npz   per-concept participation ratio and intrinsic dimension
    results/results.csv               one row per model (from --combine)

Include the raw-pixel floor by extracting it first (scripts/extract_features.py --models pixels)
and passing `pixels` to --models like any model. It is a floor for few-shot accuracy, not a model:
leave it out of the across-model correlations (column `floor`).

results.csv columns, one row per model, sorted by model name:
    model             name from docs/model_inventory.csv
    family            architecture family, from the inventory
    untrained         True for the untrained (random init) controls
    floor             True for the raw-pixel floor
    clip              True for the two OpenAI CLIP image encoders
    imagenet1k_top1   published ImageNet-1k top-1 (%) from the inventory; empty for untrained
                      controls, the pixel floor and CLIP (CLIP has no labeled ImageNet training)
    n_images          images selected (n_concepts x images per concept), the same for every model
    n_dup             of those, images dropped because their feature vector duplicated an
                      earlier image's in this model (rounded to 6 decimals); every measure
                      below uses n_images - n_dup images. Empty if the model was not checked
                      (only models run with --drop-duplicates or --redo-if-duplicates are)
    width             feature width N
    n_concepts        concepts used
    pr_concept        participation ratio of each concept's images, averaged over concepts
    pr_pooled         participation ratio of all images together
    id_concept_k{K}   local intrinsic dimension (Levina-Bickel, 1/(K-1) form), neighbors from
                      the same concept only, mean over images; K = 10, 20, 50
    id_pooled_k{K}    the same with neighbors from any concept; K = 10, 20, 50, 100.
                      The K-2 corrected value is this times (K-2)/(K-1).
    acc_m{m}          m-shot prototype accuracy, 1 - mean error over all ordered concept
                      pairs; m = 1, 2, 3, 5, 10 (5 episodes per pair by default)
    warnings          any measure that could not be computed, with the reason; else empty
An empty measure means it could not be computed (see warnings).
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_features import data_root, is_floor, is_untrained, load_inventory  # noqa: E402

from fsdim.dimension import mle_id_pointwise, participation_ratio  # noqa: E402
from fsdim.features import FeatureSet, drop_duplicates  # noqa: E402
from fsdim.fewshot import fewshot_accuracy, pairwise_error_matrix  # noqa: E402

M_VALUES = [1, 2, 3, 5, 10]       # Sorscher's notebook
K_CONCEPT = [10, 20, 50]          # proposal, "Vary K"; K must stay below P
K_POOLED = [10, 20, 50, 100]
REFERENCE_MODEL = "resnet50.tv_in1k"


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- step 1: choose the images

def find_duplicates(fs: FeatureSet) -> np.ndarray:
    """Image ids whose feature vector equals that of an earlier image (all but the first copy)."""
    keep = drop_duplicates(fs.features)
    drop = np.ones(len(fs.features), dtype=bool)
    drop[keep] = False
    return fs.image_ids[drop]


def choose_images(image_ids: np.ndarray, concept_ids: np.ndarray, duplicates: np.ndarray,
                  per_concept: int, seed: int) -> tuple[list[str], list[str]]:
    """Exactly per_concept non-duplicate images per concept; drop concepts with fewer.

    Returns (chosen image ids, sorted by concept then image id; dropped concept ids).
    The draw for a concept depends only on the seed and that concept's own images.
    """
    dup = set(duplicates.tolist())
    chosen: list[str] = []
    dropped: list[str] = []
    for c in sorted(set(concept_ids.tolist())):
        ids = sorted(i for i in image_ids[concept_ids == c].tolist() if i not in dup)
        if len(ids) < per_concept:
            dropped.append(c)
            continue
        rng = np.random.default_rng([seed, int(c.lstrip("n"))])
        pick = rng.choice(len(ids), size=per_concept, replace=False)
        chosen.extend(sorted(ids[k] for k in pick))
    return chosen, dropped


def run_select(per_concept: int | None, seed: int, root: Path) -> None:
    fs = FeatureSet.load(root / "features" / f"{REFERENCE_MODEL}.npz")
    duplicates = find_duplicates(fs)
    log(f"{len(fs.image_ids)} images, {len(set(fs.concept_ids.tolist()))} concepts in "
        f"{REFERENCE_MODEL}; {len(duplicates)} duplicate images")
    dup = set(duplicates.tolist())
    counts = {}
    for c in set(fs.concept_ids.tolist()):
        counts[c] = sum(i not in dup for i in fs.image_ids[fs.concept_ids == c].tolist())
    for P in (100, 99, 98, 95, 90, 80):
        log(f"  per concept = {P}: {sum(n >= P for n in counts.values())} concepts kept")
    if per_concept is None:
        log("Nothing saved. Rerun with --per-concept P to save the selection.")
        return
    chosen, dropped = choose_images(fs.image_ids, fs.concept_ids, duplicates, per_concept, seed)
    out = root / "results" / "selection.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "reference_model": REFERENCE_MODEL,
        "per_concept": per_concept,
        "seed": seed,
        "duplicates": sorted(duplicates.tolist()),
        "dropped_concepts": dropped,
        "image_ids": chosen,
    }, indent=1))
    log(f"saved {len(chosen)} images ({len(chosen) // per_concept} concepts x {per_concept}); "
        f"dropped {len(dropped)} concepts -> {out}")


# ---------------------------------------------------------------- step 2: one model's numbers

def load_selected(path: Path, image_ids: list[str]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Features and concept labels of the selected images, in selection order."""
    fs = FeatureSet.load(path)
    row_of = {i: k for k, i in enumerate(fs.image_ids.tolist())}
    missing = [i for i in image_ids if i not in row_of]
    if missing:
        raise ValueError(f"{path.name} lacks {len(missing)} selected images, e.g. {missing[:3]}")
    idx = np.array([row_of[i] for i in image_ids])
    return fs.features[idx], fs.concept_ids[idx], fs.meta


_CONCEPTS: list[np.ndarray] = []
_KEYS: list[str] = []


def _init_worker(concepts, keys):
    """Each worker process keeps the per-concept features and runs numpy on one thread."""
    global _CONCEPTS, _KEYS
    _CONCEPTS, _KEYS = concepts, keys
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def _part(args):
    rows, m, n_episodes, seed = args
    return pairwise_error_matrix(_CONCEPTS, m, n_episodes, seed, keys=_KEYS, rows=rows)


def parallel_error_matrix(concepts: list[np.ndarray], keys: list[str], m: int,
                          n_episodes: int, seed: int, pool, n_parts: int) -> np.ndarray:
    """pairwise_error_matrix split over processes; same result as one call over all rows.

    Rows are dealt out round-robin (row i to part i mod n_parts) because row i has K-1-i
    pairs, so contiguous blocks would be unequal.
    """
    K = len(concepts)
    jobs = [(list(range(p, K, n_parts)), m, n_episodes, seed) for p in range(n_parts)]
    total = np.zeros((K, K))
    filled = np.zeros((K, K), dtype=int)
    for part in pool.imap_unordered(_part, jobs):
        done = ~np.isnan(part)
        total[done] += part[done]
        filled += done
    off = ~np.eye(K, dtype=bool)
    if not (filled[off] == 1).all() or filled[~off].any():
        raise RuntimeError("parts did not cover every pair exactly once")
    total[~off] = np.nan
    return total


def concept_means(values: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Mean of per-point values within each concept, in order of np.unique(labels)."""
    return np.array([values[labels == c].mean() for c in np.unique(labels)])


def dimension_measures(X: np.ndarray, labels: np.ndarray) -> tuple[dict, dict, list[str]]:
    """The four quantities: PR and local ID, per concept (averaged) and pooled."""
    row: dict = {}
    per_concept: dict = {}
    warnings: list[str] = []

    t = time.time()
    pr = np.array([participation_ratio(X[labels == c]) for c in np.unique(labels)])
    per_concept["pr"] = pr
    row["pr_concept"] = float(pr.mean())
    row["pr_pooled"] = participation_ratio(X)
    log(f"  participation ratio: {time.time() - t:.0f} s")

    for scope, Ks, lab in (("concept", K_CONCEPT, labels), ("pooled", K_POOLED, None)):
        for K in Ks:
            t = time.time()
            name = f"id_{scope}_k{K}"
            try:
                pointwise = mle_id_pointwise(X, K, labels=lab)
            except ValueError as e:
                row[name] = None
                warnings.append(f"{name}: {e}")
                log(f"  WARNING {name} not computed: {e}")
                continue
            row[name] = float(pointwise.mean())
            per_concept[name] = concept_means(pointwise, labels)
            log(f"  {name} = {row[name]:.2f}: {time.time() - t:.0f} s")
    return row, per_concept, warnings


DUPLICATE_RULE = "features.drop_duplicates: rows equal after rounding to 6 decimals, first kept"


def drop_model_duplicates(X: np.ndarray, labels: np.ndarray,
                          image_ids: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Drop images whose feature vector duplicates an earlier image's in this model.

    The selection already removed images that are duplicates in the reference model, but a
    model (e.g. an untrained ResNet) can still map two different images to the same vector;
    local ID is undefined at a zero neighbor distance. A model run with this drops its own
    duplicates (first copy kept, in selection order) before every measure. Returns the kept
    features and labels and the dropped image ids.

    Rounding to 6 decimals is an absolute cutoff: for a model whose feature values are all
    below 5e-7 (untrained GoogLeNet) every vector rounds to the same one. Use it only on
    models whose pooled ID failed on duplicate points.
    """
    keep = drop_duplicates(X)
    drop = np.setdiff1d(np.arange(len(X)), keep)
    return X[keep], labels[keep], [image_ids[i] for i in drop]


def redo_if_duplicates(name: str, selection: dict, root: Path, m_values: list[int],
                       n_episodes: int, seed: int, workers: int) -> None:
    """For an existing row: rerun the whole row with --drop-duplicates if this model has
    duplicate vectors; otherwise keep its numbers (dropping nothing gives the same result) and
    only add n_dup = 0. Meant for the models whose pooled ID failed on duplicate points."""
    out = root / "results" / "rows" / f"{name}.json"
    if not out.exists():
        log(f"{name}: no row yet, skipped (run --models first)")
        return
    rec = json.loads(out.read_text())
    if "n_dup" in rec:
        log(f"{name}: already has n_dup = {rec['n_dup']}, skipped")
        return
    X, labels, _ = load_selected(root / "features" / f"{name}.npz", selection["image_ids"])
    n_dup = len(X) - len(drop_duplicates(X))
    del X, labels
    if n_dup:
        log(f"{name}: {n_dup} duplicate vectors, rerunning the whole row")
        run_model(name, selection, root, m_values, n_episodes, seed, workers, overwrite=True,
                  drop_dups=True)
        return
    keys = list(rec)
    i = keys.index("n_images") + 1
    rec = {**{k: rec[k] for k in keys[:i]}, "n_dup": 0, **{k: rec[k] for k in keys[i:]}}
    rec["settings"]["duplicate_rule"] = DUPLICATE_RULE
    rec["dropped_images"] = []
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=str))
    tmp.replace(out)
    log(f"{name}: no duplicate vectors, numbers unchanged, n_dup = 0")


def run_model(name: str, selection: dict, root: Path, m_values: list[int], n_episodes: int,
              seed: int, workers: int, overwrite: bool, drop_dups: bool = False) -> None:
    res = root / "results"
    out = res / "rows" / f"{name}.json"
    if out.exists() and not overwrite:
        log(f"{name}: exists, skipped")
        return
    start = time.time()
    X, labels, meta = load_selected(root / "features" / f"{name}.npz", selection["image_ids"])
    n_selected = int(X.shape[0])
    dropped: list[str] = []
    if drop_dups:
        X, labels, dropped = drop_model_duplicates(X, labels, selection["image_ids"])
    log(f"{name}: {X.shape[0]} images x {X.shape[1]} features"
        + (f" ({len(dropped)} duplicate vectors dropped)" if dropped else ""))

    row: dict = {"model": name, "n_images": n_selected}
    if drop_dups:
        row["n_dup"] = len(dropped)
    row.update({"width": int(X.shape[1]), "n_concepts": int(len(np.unique(labels)))})
    timings: dict = {}

    t = time.time()
    dims, per_concept, warnings = dimension_measures(X, labels)
    row.update(dims)
    timings["dimension_s"] = round(time.time() - t)

    keys = [str(c) for c in np.unique(labels)]
    concepts = [X[labels == c] for c in keys]
    errors = {}
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    with ctx.Pool(workers, initializer=_init_worker, initargs=(concepts, keys)) as pool:
        for m in m_values:
            t = time.time()
            E = parallel_error_matrix(concepts, keys, m, n_episodes, seed, pool,
                                      n_parts=workers * 4)
            errors[f"m{m}"] = E.astype(np.float32)
            row[f"acc_m{m}"] = fewshot_accuracy(E)
            timings[f"fewshot_m{m}_s"] = round(time.time() - t)
            log(f"  {m}-shot accuracy = {row[f'acc_m{m}']:.4f}: {time.time() - t:.0f} s")

    for sub in ("rows", "errors", "per_concept"):
        (res / sub).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(res / "errors" / f"{name}.npz", concepts=np.array(keys), **errors)
    np.savez_compressed(res / "per_concept" / f"{name}.npz", concepts=np.array(keys),
                        **per_concept)
    timings["total_s"] = round(time.time() - start)
    record = {**row, "settings": {"m_values": m_values, "n_episodes": n_episodes, "seed": seed,
                                  "K_concept": K_CONCEPT, "K_pooled": K_POOLED,
                                  "per_concept": selection["per_concept"],
                                  "workers": workers},
              "timings": timings, "warnings": warnings, "feature_meta": meta}
    if drop_dups:
        record["settings"]["duplicate_rule"] = DUPLICATE_RULE
        record["dropped_images"] = dropped
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, default=str))
    tmp.replace(out)  # only a finished row gets the final name
    log(f"{name}: done in {timings['total_s']} s -> {out}")


# ---------------------------------------------------------------- step 3: one table

def run_combine(root: Path) -> None:
    res = root / "results"
    inventory = {r["model"]: r for r in load_inventory()}
    rows = []
    for path in sorted((res / "rows").glob("*.json")):
        rec = json.loads(path.read_text())
        inv = inventory[rec["model"]]
        rows.append({
            "model": rec["model"], "family": inv["family"],
            "untrained": is_untrained(inv), "floor": is_floor(inv),
            "clip": rec["model"].endswith(".openai"),
            "imagenet1k_top1": inv["imagenet1k_top1"],
            **{k: v for k, v in rec.items()
               if k not in ("model", "settings", "timings", "warnings", "dropped_images",
                            "feature_meta")},
            "warnings": "; ".join(rec["warnings"]),
        })
    if not rows:
        raise SystemExit(f"no rows in {res / 'rows'}")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    out = res / "results.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    missing = sorted(set(inventory) - {r["model"] for r in rows})
    log(f"{len(rows)} models -> {out}")
    if missing:
        log(f"no row yet for {len(missing)} models: {missing}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--select", action="store_true", help="step 1: choose the images")
    p.add_argument("--per-concept", type=int, default=None,
                   help="with --select: images per concept to save")
    p.add_argument("--models", nargs="+", default=None, help="step 2: these models")
    p.add_argument("--combine", action="store_true", help="step 3: write results.csv")
    p.add_argument("--m", type=int, nargs="+", default=M_VALUES, help="shots per concept")
    p.add_argument("--episodes", type=int, default=5, help="episodes per concept pair")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int,
                   default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    p.add_argument("--overwrite", action="store_true", help="redo models whose row exists")
    p.add_argument("--drop-duplicates", action="store_true",
                   help="with --models: drop each model's duplicate feature vectors first "
                        "(6-decimal rule; not safe for untrained GoogLeNet)")
    p.add_argument("--redo-if-duplicates", action="store_true",
                   help="with --models: for existing rows, rerun with --drop-duplicates only "
                        "models that have duplicate vectors; others just gain n_dup = 0")
    args = p.parse_args()

    root = data_root()
    if args.select:
        run_select(args.per_concept, args.seed, root)
    elif args.models and args.redo_if_duplicates:
        selection = json.loads((root / "results" / "selection.json").read_text())
        for name in args.models:
            redo_if_duplicates(name, selection, root, args.m, args.episodes, args.seed,
                               args.workers)
    elif args.models:
        selection = json.loads((root / "results" / "selection.json").read_text())
        for name in args.models:
            run_model(name, selection, root, args.m, args.episodes, args.seed, args.workers,
                      args.overwrite, drop_dups=args.drop_duplicates)
    elif args.combine:
        run_combine(root)
    else:
        p.error("choose --select, --models or --combine")


if __name__ == "__main__":
    main()
