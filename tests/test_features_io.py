import numpy as np
import pytest

import importlib.util
from pathlib import Path

from fsdim.features import FeatureSet, drop_duplicates, parse_model_name, random_projection

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _inventory():
    spec = importlib.util.spec_from_file_location("extract_features",
                                                  SCRIPTS / "extract_features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_inventory()


def _fs(n=6, N=4):
    rng = np.random.default_rng(0)
    return FeatureSet(
        features=rng.standard_normal((n, N)).astype(np.float32),
        image_ids=np.array([f"img{i}" for i in range(n)]),
        concept_ids=np.array(["n01", "n01", "n02", "n02", "n03", "n03"][:n]),
        meta={"model": "toy", "layer": "penultimate", "projection_seed": None},
    )


def test_roundtrip(tmp_path):
    fs = _fs()
    fs.save(tmp_path / "toy" / "penultimate.npz")
    back = FeatureSet.load(tmp_path / "toy" / "penultimate.npz")
    np.testing.assert_array_equal(back.features, fs.features)
    np.testing.assert_array_equal(back.image_ids, fs.image_ids)
    np.testing.assert_array_equal(back.concept_ids, fs.concept_ids)
    assert back.meta == fs.meta


def test_validation():
    fs = _fs()
    with pytest.raises(ValueError):
        FeatureSet(fs.features, fs.image_ids[:-1], fs.concept_ids)
    with pytest.raises(ValueError):
        FeatureSet(fs.features, np.array(["a"] * 6), fs.concept_ids)


def test_by_concept_groups_in_order():
    groups = _fs().by_concept()
    assert list(groups) == ["n01", "n02", "n03"]
    assert all(g.shape == (2, 4) for g in groups.values())


def test_random_projection_seeded_and_skipped_when_narrow():
    X = np.random.default_rng(0).standard_normal((10, 4096))
    a, b = random_projection(X, 2048, seed=1), random_projection(X, 2048, seed=1)
    assert a.shape == (10, 2048)
    np.testing.assert_array_equal(a, b)
    narrow = X[:, :512]
    assert random_projection(narrow, 2048, seed=1) is narrow


def test_random_projection_roughly_preserves_distances():
    X = np.random.default_rng(0).standard_normal((20, 4096))
    Y = random_projection(X, 2048, seed=0)
    ratio = np.linalg.norm(Y[0] - Y[1]) / np.linalg.norm(X[0] - X[1])
    assert 0.9 < ratio < 1.1


def test_drop_duplicates_keeps_equal_norm_distinct_rows():
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])  # rows 0 and 1 share a norm
    np.testing.assert_array_equal(drop_duplicates(X), [0, 1])


@pytest.mark.parametrize("name, expected", [
    ("resnet50.untrained_s1", ("resnet50", False, 1)),
    ("resnet50.untrained_s0", ("resnet50", False, 0)),
    ("vit_base_patch16_224.untrained_s2", ("vit_base_patch16_224", False, 2)),
    ("resnet50.tv_in1k", ("resnet50.tv_in1k", True, None)),
    ("alexnet", ("alexnet", True, None)),
    ("alexnet.untrained_s0", ("alexnet", False, 0)),
    ("pixels", ("pixels", True, None)),
])
def test_parse_model_name(name, expected):
    assert parse_model_name(name) == expected


def test_every_inventory_name_parses():
    for row in _inventory():
        arch, pretrained, seed = parse_model_name(row["model"])
        assert pretrained == (row["paper"] != "control"), row["model"]
        assert (seed is None) == pretrained


def test_drop_duplicates_rounding():
    X = np.array([[1.0, 2.0], [1.0 + 1e-9, 2.0], [1.0, 2.1]])
    np.testing.assert_array_equal(drop_duplicates(X), [0, 2])


def test_load_rejects_pickles(tmp_path):
    np.savez(tmp_path / "bad.npz", features=np.zeros((2, 2)), image_ids=np.array(["a", "b"]),
             concept_ids=np.array(["c", "c"]), meta=np.array({"x": 1}, dtype=object))
    with pytest.raises(ValueError):
        FeatureSet.load(tmp_path / "bad.npz")
