"""Across-model comparison of dimensionality measures as predictors of few-shot accuracy.

Input is the table written by ``scripts/compute_results.py --combine`` (one row per model);
``load_results`` reads it into a dict of column arrays. Every statistic here treats the model
as the unit: bootstrap intervals resample models, and paired comparisons use the same resample
for both measures.

Rows with a missing value (NaN) in any of the arrays a statistic needs are dropped for that
statistic only; the number of models used is reported alongside it.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

METHODS = ("pearson", "spearman")
TEXT_COLUMNS = ("model", "family", "warnings")  # always text, even when every value is empty


# ---------------------------------------------------------------- reading results.csv

def _parse_column(values: list[str]) -> np.ndarray:
    """"True"/"False" -> bool; numbers (empty or "None" = NaN) -> float; otherwise str."""
    if values and all(v in ("True", "False") for v in values):
        return np.array([v == "True" for v in values])
    try:
        return np.array([np.nan if v in ("", "None", "nan") else float(v) for v in values])
    except ValueError:
        return np.array(values, dtype=str)


def load_results(path: str | Path) -> dict[str, np.ndarray]:
    """results.csv as {column: array}, one entry per model, in file order (sorted by model)."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames or []
    if not rows:
        raise ValueError(f"{path} has no rows")
    return {k: np.array([r[k] for r in rows], dtype=str) if k in TEXT_COLUMNS
            else _parse_column([r[k] for r in rows]) for k in fields}


def model_mask(results: dict[str, np.ndarray], group: str = "trained",
               include_clip: bool = True) -> np.ndarray:
    """Boolean mask of the models in one analysis group.

    group: "trained" (trained networks) or "untrained" (random-init controls). The raw-pixel
    floor is never included: it is an accuracy floor, not a point in the correlation.
    include_clip: keep the CLIP encoders (trained only; report results both ways).
    """
    if group not in ("trained", "untrained"):
        raise ValueError("group must be 'trained' or 'untrained'")
    untrained = results["untrained"].astype(bool)
    mask = ~results["floor"].astype(bool) & (untrained if group == "untrained" else ~untrained)
    if not include_clip:
        mask &= ~results["clip"].astype(bool)
    return mask


def dimension_columns(results: dict[str, np.ndarray]) -> list[str]:
    """The dimensionality columns: pr_concept, pr_pooled, id_concept_k*, id_pooled_k*."""
    def key(c):
        measure, scope, *k = c.split("_")
        return (measure != "pr", scope != "concept", int(k[0][1:]) if k else 0)
    return sorted((c for c in results if c.startswith(("pr_", "id_"))), key=key)


def accuracy_columns(results: dict[str, np.ndarray]) -> list[str]:
    """acc_m* columns, in increasing m."""
    return sorted((c for c in results if c.startswith("acc_m")), key=lambda c: int(c[5:]))


# ---------------------------------------------------------------- correlations

def _complete(*arrays: np.ndarray) -> np.ndarray:
    """Mask of rows that are finite in every array (2-d arrays: in every column)."""
    ok = np.ones(len(arrays[0]), dtype=bool)
    for a in arrays:
        a = np.asarray(a, dtype=np.float64)
        ok &= np.isfinite(a) if a.ndim == 1 else np.isfinite(a).all(axis=1)
    return ok


def _check_method(method: str) -> None:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")


def _rowwise_corr(X: np.ndarray, Y: np.ndarray, method: str) -> np.ndarray:
    """Correlation of each row of X with the same row of Y (B, n) -> (B,). NaN if constant."""
    if method == "spearman":
        X, Y = rankdata(X, axis=-1), rankdata(Y, axis=-1)
    X = X - X.mean(axis=-1, keepdims=True)
    Y = Y - Y.mean(axis=-1, keepdims=True)
    denom = np.sqrt((X**2).sum(axis=-1) * (Y**2).sum(axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (X * Y).sum(axis=-1) / denom
    return np.where(denom > 0, np.clip(r, -1.0, 1.0), np.nan)


def _rowwise_partial(X: np.ndarray, Y: np.ndarray, C: np.ndarray, method: str) -> np.ndarray:
    """Partial correlation of X and Y given one control C, row by row (closed form)."""
    if method == "spearman":
        X, Y, C = (rankdata(A, axis=-1) for A in (X, Y, C))
    rxy, rxc, ryc = (_rowwise_corr(A, B, "pearson") for A, B in ((X, Y), (X, C), (Y, C)))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (rxy - rxc * ryc) / np.sqrt((1 - rxc**2) * (1 - ryc**2))
    return np.clip(r, -1.0, 1.0)


def corr(x: np.ndarray, y: np.ndarray, method: str = "pearson") -> float:
    """Pearson or Spearman correlation over the rows where both are finite (NaN if < 3 rows)."""
    _check_method(method)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = _complete(x, y)
    if ok.sum() < 3:
        return float("nan")
    return float(_rowwise_corr(x[ok][None], y[ok][None], method)[0])


def _interval(samples: np.ndarray) -> tuple[float, float]:
    samples = samples[np.isfinite(samples)]
    if len(samples) == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return (float(lo), float(hi))


def _resample(n: int, n_boot: int, seed: int) -> np.ndarray:
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap_corr(x: np.ndarray, y: np.ndarray, n_boot: int, seed: int,
                   method: str = "pearson") -> tuple[float, tuple[float, float]]:
    """Correlation and 95% bootstrap interval, resampling models (rows).

    Percentile interval. Resamples in which x or y is constant are skipped.
    """
    _check_method(method)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = _complete(x, y)
    x, y = x[ok], y[ok]
    r = corr(x, y, method)
    if not np.isfinite(r):
        return r, (float("nan"), float("nan"))
    idx = _resample(len(x), n_boot, seed)
    return r, _interval(_rowwise_corr(x[idx], y[idx], method))


def paired_corr_difference(x1: np.ndarray, x2: np.ndarray, y: np.ndarray, n_boot: int,
                           seed: int, method: str = "pearson",
                           absolute: bool = False) -> tuple[float, tuple[float, float]]:
    """corr(x1, y) - corr(x2, y) with a paired bootstrap over models (same resample for both).

    absolute: compare strength, |corr(x1, y)| - |corr(x2, y)|, for measures whose expected
    signs differ (participation ratio up, intrinsic dimension down). An interval that excludes
    0 means one measure predicts y better on these models.
    Uses only models with all three values.
    """
    _check_method(method)
    x1, x2, y = (np.asarray(a, dtype=np.float64) for a in (x1, x2, y))
    ok = _complete(x1, x2, y)
    x1, x2, y = x1[ok], x2[ok], y[ok]
    f = np.abs if absolute else (lambda a: a)
    d = float(f(corr(x1, y, method)) - f(corr(x2, y, method)))
    if not np.isfinite(d):
        return d, (float("nan"), float("nan"))
    idx = _resample(len(y), n_boot, seed)
    yb = y[idx]
    boot = f(_rowwise_corr(x1[idx], yb, method)) - f(_rowwise_corr(x2[idx], yb, method))
    return d, _interval(boot)


def partial_corr(x: np.ndarray, y: np.ndarray, control: np.ndarray,
                 method: str = "pearson") -> float:
    """corr(x, y) after regressing out `control` (e.g. ImageNet-1k top-1) from both.

    control: (n,) or (n, c) for several controls. Spearman ranks every variable first.
    Uses the rows where every value is finite; NaN if fewer than (controls + 3) rows.
    """
    _check_method(method)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    C = np.asarray(control, dtype=np.float64)
    C = C[:, None] if C.ndim == 1 else C
    ok = _complete(x, y, C)
    x, y, C = x[ok], y[ok], C[ok]
    if len(x) < C.shape[1] + 3:
        return float("nan")
    if method == "spearman":
        x, y = rankdata(x), rankdata(y)
        C = np.column_stack([rankdata(c) for c in C.T])
    A = np.column_stack([np.ones(len(x)), C])
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return float(_rowwise_corr(rx[None], ry[None], "pearson")[0])


def bootstrap_partial_corr(x: np.ndarray, y: np.ndarray, control: np.ndarray, n_boot: int,
                           seed: int, method: str = "pearson"
                           ) -> tuple[float, tuple[float, float]]:
    """partial_corr with one control and a 95% bootstrap interval over models."""
    _check_method(method)
    x, y, c = (np.asarray(a, dtype=np.float64) for a in (x, y, control))
    if c.ndim != 1:
        raise ValueError("bootstrap_partial_corr takes one control variable")
    ok = _complete(x, y, c)
    x, y, c = x[ok], y[ok], c[ok]
    r = partial_corr(x, y, c, method)
    if not np.isfinite(r):
        return r, (float("nan"), float("nan"))
    idx = _resample(len(x), n_boot, seed)
    return r, _interval(_rowwise_partial(x[idx], y[idx], c[idx], method))


def permutation_pvalue(x: np.ndarray, y: np.ndarray, n_perm: int, seed: int,
                       method: str = "pearson") -> float:
    """Two-sided permutation p-value for corr(x, y): shuffles y across models.

    Returns (1 + #{|r_perm| >= |r|}) / (1 + n_perm), so never exactly 0.
    """
    _check_method(method)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = _complete(x, y)
    x, y = x[ok], y[ok]
    r = corr(x, y, method)
    if not np.isfinite(r):
        return float("nan")
    rng = np.random.default_rng(seed)
    perm = rng.random((n_perm, len(y))).argsort(axis=1)
    null = _rowwise_corr(np.broadcast_to(x, perm.shape), y[perm], method)
    return float((1 + np.sum(np.abs(null) >= abs(r) - 1e-12)) / (1 + n_perm))


# ---------------------------------------------------------------- summary tables

def predictor_table(results: dict[str, np.ndarray], measures: list[str], target: str,
                    mask: np.ndarray, n_boot: int, seed: int, method: str = "pearson",
                    control: str | None = "imagenet1k_top1",
                    n_perm: int = 0) -> list[dict]:
    """One row per measure: its correlation with `target` across the masked models.

    Keys: measure, n, r, lo, hi (95% bootstrap interval), and if n_perm > 0 p (permutation
    p-value); if `control` is given and has values for at least 4 of these models, also
    n_partial, partial_r, partial_lo, partial_hi. Every measure uses the same seed, so the
    bootstrap resamples are the same across measures (when they have the same models).
    """
    mask = np.asarray(mask, dtype=bool)
    y = results[target][mask]
    c = results[control][mask] if control else None
    rows = []
    for name in measures:
        x = results[name][mask]
        r, (lo, hi) = bootstrap_corr(x, y, n_boot, seed, method)
        row = {"measure": name, "n": int(_complete(x, y).sum()), "r": r, "lo": lo, "hi": hi}
        if n_perm > 0:
            row["p"] = permutation_pvalue(x, y, n_perm, seed, method)
        if c is not None and _complete(x, y, c).sum() >= 4:
            pr, (plo, phi) = bootstrap_partial_corr(x, y, c, n_boot, seed, method)
            row.update(n_partial=int(_complete(x, y, c).sum()), partial_r=pr,
                       partial_lo=plo, partial_hi=phi)
        rows.append(row)
    return rows


def compare_predictors(results: dict[str, np.ndarray], measures: list[str], target: str,
                       mask: np.ndarray, n_boot: int, seed: int, method: str = "pearson",
                       absolute: bool = True) -> list[dict]:
    """Paired bootstrap difference in correlation for every pair of measures (i < j).

    Keys: a, b, n, diff (= |r_a| - |r_b| if absolute, else r_a - r_b), lo, hi.
    """
    mask = np.asarray(mask, dtype=bool)
    y = results[target][mask]
    rows = []
    for i, a in enumerate(measures):
        for b in measures[i + 1:]:
            xa, xb = results[a][mask], results[b][mask]
            d, (lo, hi) = paired_corr_difference(xa, xb, y, n_boot, seed, method, absolute)
            rows.append({"a": a, "b": b, "n": int(_complete(xa, xb, y).sum()),
                         "diff": d, "lo": lo, "hi": hi})
    return rows


def format_table(rows: list[dict], digits: int = 3) -> str:
    """Plain-text table of a list of dicts (for printing in notebooks without pandas)."""
    if not rows:
        return "(empty)"
    keys = list(dict.fromkeys(k for r in rows for k in r))

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)

    cells = [[fmt(r.get(k, "")) for k in keys] for r in rows]
    widths = [max(len(k), *(len(c[i]) for c in cells)) for i, k in enumerate(keys)]
    lines = ["  ".join(k.ljust(w) for k, w in zip(keys, widths)),
             "  ".join("-" * w for w in widths)]
    lines += ["  ".join(c.ljust(w) for c, w in zip(cell, widths)) for cell in cells]
    return "\n".join(lines)
