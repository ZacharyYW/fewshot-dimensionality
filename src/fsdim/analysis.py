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
#
# Every statistic is computed from weights on the models: a bootstrap resample is the number
# of times each model is drawn, and the correlation over the resampled (repeated) models equals
# the weighted correlation with those counts. This makes the model-level and the family-level
# (cluster) bootstrap the same computation, and keeps it vectorized over resamples.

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


def _as_controls(control) -> np.ndarray:
    C = np.asarray(control, dtype=np.float64)
    return C[:, None] if C.ndim == 1 else C


def _weighted_ranks(v: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) of v within the sample that repeats model i W[b, i] times.

    v: (n,) values; W: (B, n) non-negative integer weights. Returns (B, n). Equals
    scipy.stats.rankdata(np.repeat(v, W[b])) mapped back to the models.
    """
    order = np.argsort(v, kind="stable")
    vs = v[order]
    starts = np.flatnonzero(np.r_[True, vs[1:] != vs[:-1]])  # first index of each tie group
    group = np.cumsum(np.r_[True, vs[1:] != vs[:-1]]) - 1     # tie group of each sorted model
    gw = np.add.reduceat(W[:, order], starts, axis=1)          # (B, G) weight per tie group
    mid = np.cumsum(gw, axis=1) - gw + (gw + 1) / 2
    ranks = np.empty(W.shape)
    ranks[:, order] = mid[:, group]
    return ranks


def _wcorr(X: np.ndarray, Y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted Pearson correlation per row: X, Y broadcast to W's (B, n). NaN if constant."""
    sw = W.sum(axis=1, keepdims=True)
    dx = X - (W * X).sum(axis=1, keepdims=True) / sw
    dy = Y - (W * Y).sum(axis=1, keepdims=True) / sw
    vx, vy = (W * dx**2).sum(axis=1), (W * dy**2).sum(axis=1)
    tiny = 1e-12 * np.maximum((W * X**2).sum(axis=1), (W * Y**2).sum(axis=1)) + 1e-300
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (W * dx * dy).sum(axis=1) / np.sqrt(vx * vy)
    return np.where((vx > tiny) & (vy > tiny), np.clip(r, -1.0, 1.0), np.nan)


def _wresid(v: np.ndarray, A: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Residual of v (B, n) after weighted least squares on A (B, n, p), per row."""
    AtW = np.swapaxes(A, 1, 2) * W[:, None, :]
    beta = np.linalg.pinv(AtW @ A) @ (AtW @ v[..., None])
    return v - (A @ beta)[..., 0]


def _stat(x: np.ndarray, y: np.ndarray, W: np.ndarray, method: str,
          C: np.ndarray | None = None) -> np.ndarray:
    """Correlation (C None) or partial correlation given controls C (n, p), per weight row."""
    B = len(W)
    if method == "spearman":
        X, Y = _weighted_ranks(x, W), _weighted_ranks(y, W)
        Cs = None if C is None else [_weighted_ranks(c, W) for c in C.T]
    else:
        X, Y = np.broadcast_to(x, W.shape), np.broadcast_to(y, W.shape)
        Cs = None if C is None else [np.broadcast_to(c, W.shape) for c in C.T]
    if Cs is None:
        return _wcorr(X, Y, W)
    A = np.stack([np.ones(W.shape), *Cs], axis=2)  # (B, n, 1 + p)
    return _wcorr(_wresid(X, A, W), _wresid(Y, A, W), W).reshape(B)


def _resample_weights(n: int, n_boot: int, seed: int,
                      groups: np.ndarray | None = None) -> np.ndarray:
    """(n_boot, n) bootstrap counts: models drawn with replacement, or, with groups, whole
    groups (e.g. architecture families) drawn with replacement and every member kept."""
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        return np.stack([np.bincount(row, minlength=n) for row in idx]).astype(np.float64)
    labels, member_of = np.unique(np.asarray(groups), return_inverse=True)
    G = len(labels)
    draws = rng.integers(0, G, size=(n_boot, G))
    counts = np.stack([np.bincount(row, minlength=G) for row in draws]).astype(np.float64)
    return counts[:, member_of]


def _interval(samples: np.ndarray) -> tuple[float, float]:
    samples = samples[np.isfinite(samples)]
    if len(samples) == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return (float(lo), float(hi))


def _nan_interval() -> tuple[float, float]:
    return (float("nan"), float("nan"))


def corr(x: np.ndarray, y: np.ndarray, method: str = "pearson") -> float:
    """Pearson or Spearman correlation over the rows where both are finite (NaN if < 3 rows)."""
    _check_method(method)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = _complete(x, y)
    if ok.sum() < 3:
        return float("nan")
    return float(_stat(x[ok], y[ok], np.ones((1, ok.sum())), method)[0])


def bootstrap_corr(x: np.ndarray, y: np.ndarray, n_boot: int, seed: int,
                   method: str = "pearson", groups: np.ndarray | None = None
                   ) -> tuple[float, tuple[float, float]]:
    """Correlation and 95% bootstrap interval, resampling models (rows).

    groups: one label per model (e.g. its architecture family). If given, whole groups are
    resampled, so related models (ResNet18-152, ConvNeXt atto-large) count as one unit of
    evidence rather than many. Percentile interval; resamples in which x or y is constant are
    skipped.
    """
    _check_method(method)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = _complete(x, y)
    x, y = x[ok], y[ok]
    g = None if groups is None else np.asarray(groups)[ok]
    r = corr(x, y, method)
    if not np.isfinite(r):
        return r, _nan_interval()
    W = _resample_weights(len(x), n_boot, seed, g)
    return r, _interval(_stat(x, y, W, method))


def paired_corr_difference(x1: np.ndarray, x2: np.ndarray, y: np.ndarray, n_boot: int,
                           seed: int, method: str = "pearson", absolute: bool = False,
                           groups: np.ndarray | None = None
                           ) -> tuple[float, tuple[float, float]]:
    """corr(x1, y) - corr(x2, y) with a paired bootstrap over models (same resample for both).

    absolute: compare strength, |corr(x1, y)| - |corr(x2, y)|, for measures whose expected
    signs differ (participation ratio up, intrinsic dimension down). An interval that excludes
    0 means one measure predicts y better on these models.
    groups: resample whole groups (see bootstrap_corr). Uses only models with all three values.
    """
    _check_method(method)
    x1, x2, y = (np.asarray(a, dtype=np.float64) for a in (x1, x2, y))
    ok = _complete(x1, x2, y)
    x1, x2, y = x1[ok], x2[ok], y[ok]
    g = None if groups is None else np.asarray(groups)[ok]
    f = np.abs if absolute else (lambda a: a)
    d = float(f(corr(x1, y, method)) - f(corr(x2, y, method)))
    if not np.isfinite(d):
        return d, _nan_interval()
    W = _resample_weights(len(y), n_boot, seed, g)
    return d, _interval(f(_stat(x1, y, W, method)) - f(_stat(x2, y, W, method)))


def partial_corr(x: np.ndarray, y: np.ndarray, control: np.ndarray,
                 method: str = "pearson") -> float:
    """corr(x, y) after regressing out `control` (e.g. ImageNet-1k top-1) from both.

    control: (n,) or (n, c) for several controls (e.g. top-1 and log feature width).
    Spearman ranks every variable first. Uses the rows where every value is finite; NaN if
    fewer than (controls + 3) rows.
    """
    _check_method(method)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    C = _as_controls(control)
    ok = _complete(x, y, C)
    if ok.sum() < C.shape[1] + 3:
        return float("nan")
    return float(_stat(x[ok], y[ok], np.ones((1, ok.sum())), method, C[ok])[0])


def bootstrap_partial_corr(x: np.ndarray, y: np.ndarray, control: np.ndarray, n_boot: int,
                           seed: int, method: str = "pearson",
                           groups: np.ndarray | None = None
                           ) -> tuple[float, tuple[float, float]]:
    """partial_corr and a 95% bootstrap interval over models (or groups, see bootstrap_corr).

    control: (n,) or (n, c).
    """
    _check_method(method)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    C = _as_controls(control)
    ok = _complete(x, y, C)
    x, y, C = x[ok], y[ok], C[ok]
    g = None if groups is None else np.asarray(groups)[ok]
    r = partial_corr(x, y, C, method)
    if not np.isfinite(r):
        return r, _nan_interval()
    W = _resample_weights(len(x), n_boot, seed, g)
    return r, _interval(_stat(x, y, W, method, C))


def permutation_pvalue(x: np.ndarray, y: np.ndarray, n_perm: int, seed: int,
                       method: str = "pearson") -> float:
    """Two-sided permutation p-value for corr(x, y): shuffles y across models.

    Returns (1 + #{|r_perm| >= |r|}) / (1 + n_perm), so never exactly 0. Treats models as
    exchangeable, so it ignores family structure; prefer the grouped bootstrap interval.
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
    if method == "spearman":
        x, y = rankdata(x), rankdata(y)
    null = _wcorr(np.broadcast_to(x, perm.shape), y[perm], np.ones(perm.shape))
    return float((1 + np.sum(np.abs(null) >= abs(r) - 1e-12)) / (1 + n_perm))


# ---------------------------------------------------------------- summary tables

def _controls_list(control) -> list[str]:
    if control is None:
        return []
    return [control] if isinstance(control, str) else list(control)


def predictor_table(results: dict[str, np.ndarray], measures: list[str], target: str,
                    mask: np.ndarray, n_boot: int, seed: int, method: str = "pearson",
                    control: str | list[str] | None = "imagenet1k_top1",
                    n_perm: int = 0, cluster: str | None = None) -> list[dict]:
    """One row per measure: its correlation with `target` across the masked models.

    Keys: measure, n, r, lo, hi (95% bootstrap interval), and if n_perm > 0 p (permutation
    p-value). If `control` (one column or a list of columns, e.g. ["imagenet1k_top1",
    "log_width"]) has values for at least (controls + 3) of these models, also controls,
    n_partial, partial_r, partial_lo, partial_hi. A measure that is itself a control gets no
    partial. cluster: column to resample by (e.g. "family"); default resamples models.
    Every measure uses the same seed, so the resamples match across measures that have the
    same models.
    """
    mask = np.asarray(mask, dtype=bool)
    y = results[target][mask]
    controls = _controls_list(control)
    C = np.column_stack([results[c][mask] for c in controls]) if controls else None
    g = results[cluster][mask] if cluster else None
    rows = []
    for name in measures:
        x = results[name][mask]
        r, (lo, hi) = bootstrap_corr(x, y, n_boot, seed, method, groups=g)
        row = {"measure": name, "n": int(_complete(x, y).sum()), "r": r, "lo": lo, "hi": hi}
        if n_perm > 0:
            row["p"] = permutation_pvalue(x, y, n_perm, seed, method)
        if C is not None and name not in controls and \
                _complete(x, y, C).sum() >= C.shape[1] + 3:
            pr, (plo, phi) = bootstrap_partial_corr(x, y, C, n_boot, seed, method, groups=g)
            row.update(controls="+".join(controls), n_partial=int(_complete(x, y, C).sum()),
                       partial_r=pr, partial_lo=plo, partial_hi=phi)
        rows.append(row)
    return rows


def compare_predictors(results: dict[str, np.ndarray], measures: list[str], target: str,
                       mask: np.ndarray, n_boot: int, seed: int, method: str = "pearson",
                       absolute: bool = True, cluster: str | None = None) -> list[dict]:
    """Paired bootstrap difference in correlation for every pair of measures (i < j).

    Keys: a, b, n, diff (= |r_a| - |r_b| if absolute, else r_a - r_b), lo, hi.
    cluster: column to resample by (e.g. "family").
    """
    mask = np.asarray(mask, dtype=bool)
    y = results[target][mask]
    g = results[cluster][mask] if cluster else None
    rows = []
    for i, a in enumerate(measures):
        for b in measures[i + 1:]:
            xa, xb = results[a][mask], results[b][mask]
            d, (lo, hi) = paired_corr_difference(xa, xb, y, n_boot, seed, method, absolute,
                                                 groups=g)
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
