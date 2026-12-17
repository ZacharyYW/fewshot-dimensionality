import csv

import numpy as np
import pytest
from scipy import stats

from fsdim import analysis as an
from fsdim.synthetic import demo_results


def _xy(n=40, r=0.6, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    y = r * x + np.sqrt(1 - r**2) * rng.standard_normal(n)
    return x, y


# ---------------------------------------------------------------- correlations

def test_corr_matches_scipy():
    x, y = _xy()
    assert an.corr(x, y) == pytest.approx(stats.pearsonr(x, y)[0])
    assert an.corr(x, y, "spearman") == pytest.approx(stats.spearmanr(x, y)[0])


def test_corr_spearman_handles_ties():
    x = np.array([1, 1, 2, 3, 3, 4.0])
    y = np.array([2, 1, 3, 3, 5, 6.0])
    assert an.corr(x, y, "spearman") == pytest.approx(stats.spearmanr(x, y)[0])


def test_corr_drops_nan_rows_and_degenerate_cases():
    x, y = _xy()
    xn = x.copy()
    xn[[3, 7]] = np.nan
    keep = np.isfinite(xn)
    assert an.corr(xn, y) == pytest.approx(an.corr(x[keep], y[keep]))
    assert np.isnan(an.corr([1.0, 2.0], [3.0, 4.0]))         # fewer than 3 rows
    assert np.isnan(an.corr(np.ones(5), np.arange(5.0)))      # constant
    with pytest.raises(ValueError):
        an.corr(x, y, "kendall")


def test_bootstrap_corr_interval_contains_estimate_and_is_seeded():
    x, y = _xy()
    r, (lo, hi) = an.bootstrap_corr(x, y, n_boot=2000, seed=1)
    assert r == pytest.approx(an.corr(x, y))
    assert lo < r < hi
    assert an.bootstrap_corr(x, y, 2000, seed=1) == (r, (lo, hi))
    assert an.bootstrap_corr(x, y, 2000, seed=2)[1] != (lo, hi)


def test_bootstrap_corr_coverage():
    """The 95% interval covers the true correlation in roughly 95% of datasets."""
    hits = 0
    for s in range(200):
        x, y = _xy(n=60, r=0.5, seed=s)
        _, (lo, hi) = an.bootstrap_corr(x, y, n_boot=500, seed=s)
        hits += lo <= 0.5 <= hi
    assert 0.85 <= hits / 200 <= 0.99


def test_bootstrap_interval_narrows_with_more_models():
    width = []
    for n in (20, 200):
        x, y = _xy(n=n)
        _, (lo, hi) = an.bootstrap_corr(x, y, 1000, seed=0)
        width.append(hi - lo)
    assert width[1] < width[0] / 2


def test_paired_difference_of_identical_measures_is_zero():
    x, y = _xy()
    d, (lo, hi) = an.paired_corr_difference(x, x, y, 500, seed=0)
    assert d == 0 and lo == 0 and hi == 0


def test_paired_difference_detects_better_predictor():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(60)
    good = y + 0.3 * rng.standard_normal(60)
    weak = y + 2.0 * rng.standard_normal(60)
    d, (lo, hi) = an.paired_corr_difference(good, weak, y, 2000, seed=0)
    assert d == pytest.approx(an.corr(good, y) - an.corr(weak, y))
    assert lo > 0


def test_paired_difference_absolute_compares_strength():
    x, y = _xy(r=0.8)
    d, _ = an.paired_corr_difference(x, -x, y, 200, seed=0)
    assert d == pytest.approx(2 * an.corr(x, y))
    d_abs, (lo, hi) = an.paired_corr_difference(x, -x, y, 200, seed=0, absolute=True)
    assert d_abs == pytest.approx(0) and lo == pytest.approx(0) and hi == pytest.approx(0)


def test_partial_corr_removes_shared_cause():
    rng = np.random.default_rng(0)
    c = rng.standard_normal(500)
    x = c + 0.5 * rng.standard_normal(500)
    y = c + 0.5 * rng.standard_normal(500)
    assert an.corr(x, y) > 0.7
    assert abs(an.partial_corr(x, y, c)) < 0.1


def test_partial_corr_matches_closed_form_and_bootstrap_point():
    rng = np.random.default_rng(1)
    c = rng.standard_normal(50)
    x = c + rng.standard_normal(50)
    y = 0.5 * x + c + rng.standard_normal(50)
    rxy, rxc, ryc = an.corr(x, y), an.corr(x, c), an.corr(y, c)
    closed = (rxy - rxc * ryc) / np.sqrt((1 - rxc**2) * (1 - ryc**2))
    assert an.partial_corr(x, y, c) == pytest.approx(closed)
    r, (lo, hi) = an.bootstrap_partial_corr(x, y, c, 1000, seed=0)
    assert r == pytest.approx(closed) and lo < r < hi
    rs, _ = an.bootstrap_partial_corr(x, y, c, 200, seed=0, method="spearman")
    assert rs == pytest.approx(an.partial_corr(x, y, c, "spearman"))


def test_partial_corr_several_controls_and_nan_rows():
    rng = np.random.default_rng(2)
    C = rng.standard_normal((80, 2))
    x = C.sum(1) + 0.3 * rng.standard_normal(80)
    y = C.sum(1) + 0.3 * rng.standard_normal(80)
    assert abs(an.partial_corr(x, y, C)) < 0.3
    c = C[:, 0].copy()
    c[:5] = np.nan  # e.g. CLIP and untrained models have no ImageNet top-1
    assert an.partial_corr(x, y, c) == pytest.approx(an.partial_corr(x[5:], y[5:], c[5:]))


def test_permutation_pvalue():
    x, y = _xy(n=40, r=0.7)
    assert an.permutation_pvalue(x, y, 999, seed=0) == pytest.approx(1 / 1000)
    rng = np.random.default_rng(3)
    p_null = [an.permutation_pvalue(rng.standard_normal(30), rng.standard_normal(30), 199, s)
              for s in range(100)]
    assert 0.02 <= np.mean(np.array(p_null) < 0.05) <= 0.12


# ---------------------------------------------------------------- results table

def _write_csv(path, cols):
    keys = list(cols)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for i in range(len(cols["model"])):
            w.writerow({k: ("" if isinstance(cols[k][i], float) and np.isnan(cols[k][i])
                            else cols[k][i].item()) for k in keys})


def test_load_results_parses_types(tmp_path):
    cols = demo_results(seed=0)
    _write_csv(tmp_path / "results.csv", cols)
    back = an.load_results(tmp_path / "results.csv")
    assert list(back) == list(cols)
    assert back["untrained"].dtype == bool and back["floor"].dtype == bool
    assert back["model"].dtype.kind == "U" and back["warnings"].dtype.kind == "U"
    for k in an.dimension_columns(back) + an.accuracy_columns(back) + ["imagenet1k_top1"]:
        np.testing.assert_allclose(back[k], cols[k], equal_nan=True)
    assert np.isnan(back["imagenet1k_top1"][back["untrained"]]).all()


def test_load_results_empty_values_and_none(tmp_path):
    path = tmp_path / "r.csv"
    path.write_text("model,untrained,floor,clip,acc_m5,warnings\n"
                    "a,False,False,False,0.9,\nb,True,False,False,,x: failed\n"
                    "c,False,False,False,None,\n")
    r = an.load_results(path)
    np.testing.assert_array_equal(r["untrained"], [False, True, False])
    assert r["acc_m5"][0] == 0.9 and np.isnan(r["acc_m5"][1:]).all()
    assert r["warnings"][1] == "x: failed"


def test_column_helpers_order():
    cols = demo_results()
    assert an.dimension_columns(cols) == [
        "pr_concept", "pr_pooled", "id_concept_k10", "id_concept_k20", "id_concept_k50",
        "id_pooled_k10", "id_pooled_k20", "id_pooled_k50", "id_pooled_k100"]
    assert an.accuracy_columns(cols) == ["acc_m1", "acc_m2", "acc_m3", "acc_m5", "acc_m10"]


def test_model_mask_groups():
    cols = demo_results(n_trained=10, n_untrained=5, n_clip=2)
    trained = an.model_mask(cols, "trained")
    untrained = an.model_mask(cols, "untrained")
    no_clip = an.model_mask(cols, "trained", include_clip=False)
    assert trained.sum() == 10 and untrained.sum() == 5 and no_clip.sum() == 8
    assert not (trained & untrained).any()
    floor = cols["floor"]
    assert floor.sum() == 1 and not (floor & (trained | untrained)).any()
    with pytest.raises(ValueError):
        an.model_mask(cols, "all")


def test_predictor_table_recovers_demo_structure():
    cols = demo_results(seed=0)
    mask = an.model_mask(cols, "trained")
    rows = an.predictor_table(cols, an.dimension_columns(cols), "acc_m5", mask, n_boot=500,
                              seed=0, n_perm=99)
    by = {r["measure"]: r for r in rows}
    assert by["pr_concept"]["lo"] > 0          # built in: higher per-concept PR, higher acc
    assert by["pr_pooled"]["hi"] < 0           # pooled PR goes the other way
    assert by["id_pooled_k10"]["hi"] < 0
    assert abs(by["id_pooled_k10"]["r"]) > abs(by["id_pooled_k100"]["r"])
    assert all(r["n"] == 39 for r in rows)
    assert all(r["n_partial"] == 37 for r in rows)  # the 2 CLIP models lack top-1
    assert all(0 < r["p"] <= 1 for r in rows)


def test_predictor_table_without_control_and_untrained():
    cols = demo_results(seed=0)
    rows = an.predictor_table(cols, ["pr_concept"], "acc_m5", an.model_mask(cols, "untrained"),
                              n_boot=100, seed=0)
    assert "partial_r" not in rows[0]  # untrained models have no top-1
    rows = an.predictor_table(cols, ["pr_concept"], "acc_m5", an.model_mask(cols), 100, 0,
                              control=None)
    assert "partial_r" not in rows[0] and "p" not in rows[0]


def test_compare_predictors_pairs():
    cols = demo_results(seed=0)
    measures = ["pr_concept", "id_pooled_k10", "id_pooled_k100"]
    rows = an.compare_predictors(cols, measures, "acc_m5", an.model_mask(cols), 500, seed=0)
    assert [(r["a"], r["b"]) for r in rows] == [
        ("pr_concept", "id_pooled_k10"), ("pr_concept", "id_pooled_k100"),
        ("id_pooled_k10", "id_pooled_k100")]
    k10_vs_k100 = rows[2]
    assert k10_vs_k100["diff"] > 0


def test_format_table():
    text = an.format_table([{"measure": "pr", "r": 0.51234, "lo": float("nan")},
                            {"measure": "id_pooled_k50", "r": -0.2}])
    lines = text.splitlines()
    assert lines[0].split() == ["measure", "r", "lo"]
    assert "0.512" in lines[2] and "-0.200" in lines[3]
    assert an.format_table([]) == "(empty)"


# ---------------------------------------------------------------- weights and clusters

def test_weighted_statistics_equal_the_repeated_sample():
    """A resample's weighted statistic equals the statistic on the models repeated."""
    rng = np.random.default_rng(0)
    n = 25
    x = np.round(rng.standard_normal(n), 1)  # ties
    y = np.round(x + rng.standard_normal(n), 1)
    C = rng.standard_normal((n, 2))
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(5)]).astype(float)
    for b, w in enumerate(W):
        idx = np.repeat(np.arange(n), w.astype(int))
        assert an._stat(x, y, W, "pearson")[b] == pytest.approx(stats.pearsonr(x[idx], y[idx])[0])
        assert an._stat(x, y, W, "spearman")[b] == pytest.approx(
            stats.spearmanr(x[idx], y[idx])[0])
        np.testing.assert_allclose(an._weighted_ranks(x, W)[b][w > 0],
                                   _ranks_of_repeated(x, w)[w > 0])
        for method in ("pearson", "spearman"):
            assert an._stat(x, y, W, method, C)[b] == pytest.approx(
                an.partial_corr(x[idx], y[idx], C[idx], method))


def _ranks_of_repeated(x, w):
    idx = np.repeat(np.arange(len(x)), w.astype(int))
    r = stats.rankdata(x[idx])
    out = np.full(len(x), np.nan)
    out[idx] = r
    return out


def test_resample_weights():
    W = an._resample_weights(10, 50, seed=0)
    assert W.shape == (50, 10) and (W.sum(1) == 10).all()
    groups = np.array(list("aaabbbbccd"))
    Wg = an._resample_weights(10, 50, seed=0, groups=groups)
    for g in "abcd":  # members of a group always share a count
        members = Wg[:, groups == g]
        assert (members == members[:, :1]).all()
    assert (Wg[:, groups == "a"][:, 0] + Wg[:, groups == "b"][:, 0] + Wg[:, groups == "c"][:, 0]
            + Wg[:, groups == "d"][:, 0] == 4).all()  # 4 groups drawn per resample
    with pytest.raises(ValueError):
        an._resample_weights(10, 0, seed=0)


def _families(n_fam=10, per=4, spread=0.05, seed=0):
    """Families of near-identical models: the evidence is n_fam points, not n_fam * per."""
    rng = np.random.default_rng(seed)
    fx, fy = rng.standard_normal(n_fam), rng.standard_normal(n_fam)
    fy = 0.5 * fx + np.sqrt(0.75) * fy
    g = np.repeat(np.arange(n_fam), per)
    x = fx[g] + spread * rng.standard_normal(len(g))
    y = fy[g] + spread * rng.standard_normal(len(g))
    return x, y, g


def test_cluster_bootstrap_is_wider_for_clustered_models():
    widths = []
    for s in range(10):
        x, y, g = _families(seed=s)
        _, (lo, hi) = an.bootstrap_corr(x, y, 1000, seed=0)
        _, (glo, ghi) = an.bootstrap_corr(x, y, 1000, seed=0, groups=g)
        widths.append((ghi - glo) / (hi - lo))
    assert np.median(widths) > 1.5  # sqrt(4) = 2 in the limit of identical members


def test_cluster_bootstrap_with_singleton_groups_matches_model_bootstrap():
    x, y = _xy(n=50)
    _, (lo, hi) = an.bootstrap_corr(x, y, 4000, seed=0)
    _, (glo, ghi) = an.bootstrap_corr(x, y, 4000, seed=1, groups=np.arange(50))
    assert glo == pytest.approx(lo, abs=0.05) and ghi == pytest.approx(hi, abs=0.05)


def test_cluster_bootstrap_drops_nan_rows_with_their_groups():
    x, y, g = _families()
    xn = x.copy()
    xn[:3] = np.nan
    a = an.bootstrap_corr(xn, y, 500, seed=0, groups=g)
    b = an.bootstrap_corr(x[3:], y[3:], 500, seed=0, groups=g[3:])
    assert a == b
    d = an.paired_corr_difference(xn, x, y, 200, seed=0, groups=g)
    assert np.isfinite(d[0]) and np.isfinite(d[1]).all()


def test_bootstrap_partial_corr_two_controls():
    rng = np.random.default_rng(4)
    C = rng.standard_normal((60, 2))
    x = C @ [1.0, 0.5] + rng.standard_normal(60)
    y = 0.6 * x + C @ [0.5, 1.0] + rng.standard_normal(60)
    r, (lo, hi) = an.bootstrap_partial_corr(x, y, C, 1000, seed=0)
    assert r == pytest.approx(an.partial_corr(x, y, C))
    assert lo < r < hi and lo > 0
    g = np.repeat(np.arange(20), 3)
    rg, (glo, ghi) = an.bootstrap_partial_corr(x, y, C, 1000, seed=0, groups=g)
    assert rg == r and glo < r < ghi


def test_predictor_table_several_controls_and_cluster():
    cols = demo_results(seed=0)
    cols["log_width"] = np.log(cols["width"])
    mask = an.model_mask(cols, "trained")
    rows = an.predictor_table(cols, ["pr_concept", "log_width"], "acc_m5", mask, 300, seed=0,
                              control=["imagenet1k_top1", "log_width"], cluster="family")
    assert rows[0]["controls"] == "imagenet1k_top1+log_width"
    assert rows[0]["n_partial"] == 37
    assert "partial_r" not in rows[1]  # a control is not partialled on itself
    naive = an.predictor_table(cols, ["pr_concept"], "acc_m5", mask, 300, seed=0)
    assert naive[0]["r"] == rows[0]["r"]
    untrained = an.predictor_table(cols, ["pr_concept"], "acc_m5", an.model_mask(cols, "untrained"),
                                   300, seed=0, control="log_width", cluster="family")
    assert untrained[0]["n_partial"] == 34
    cmp = an.compare_predictors(cols, ["pr_concept", "pr_pooled"], "acc_m5", mask, 300, 0,
                                cluster="family")
    assert cmp[0]["lo"] <= cmp[0]["diff"] <= cmp[0]["hi"]
