"""Tests for scripts/extract_features.py and scripts/compute_results.py on small fake data.

The compute_results test runs the whole pipeline (select -> per-model rows -> results.csv)
on synthetic FeatureSets and reads the table back with fsdim.analysis, so a format change on
either side breaks a test rather than the real run.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from fsdim import analysis as an
from fsdim import synthetic as syn
from fsdim.features import FeatureSet
from fsdim.fewshot import pairwise_error_matrix

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # so worker processes can unpickle its functions by name
    spec.loader.exec_module(mod)
    return mod


ef = _load("extract_features")
cr = _load("compute_results")


# ---------------------------------------------------------------- extract_features.py

def test_inventory_is_consistent():
    rows = ef.load_inventory()
    names = [r["model"] for r in rows]
    assert len(names) == len(set(names))
    assert sum(ef.is_floor(r) for r in rows) == 1
    untrained = [r for r in rows if ef.is_untrained(r)]
    trained = [r for r in rows if not ef.is_untrained(r) and not ef.is_floor(r)]
    assert all(r["model"].split(".")[1].startswith("untrained_s") for r in untrained)
    assert all(r["imagenet1k_top1"] == "" for r in untrained)
    for r in trained:
        if not r["model"].endswith(".openai"):
            assert 0 < float(r["imagenet1k_top1"]) < 100, r["model"]
    # Every untrained architecture is a trained architecture in the table.
    trained_arch = {r["model"].split(".")[0] for r in trained}
    assert {r["model"].split(".")[0] for r in untrained} <= trained_arch


def test_select_models():
    rows = ef.load_inventory()
    pick = ef.select_models(rows, names=["alexnet", "pixels"], pilot=False, trained=False,
                            untrained=False)
    assert [r["model"] for r in pick] == ["alexnet", "pixels"]
    with pytest.raises(SystemExit):
        ef.select_models(rows, names=["not_a_model"], pilot=False, trained=False,
                         untrained=False)
    everything = ef.select_models(rows, names=None, pilot=False, trained=False, untrained=False)
    assert "pixels" not in {r["model"] for r in everything}  # floor only by name
    assert len(everything) == len(rows) - 1
    trained = ef.select_models(rows, names=None, pilot=False, trained=True, untrained=False)
    untrained = ef.select_models(rows, names=None, pilot=False, trained=False, untrained=True)
    assert len(trained) + len(untrained) == len(everything)
    assert all(ef.is_untrained(r) for r in untrained)
    pilot = ef.select_models(rows, names=None, pilot=True, trained=True, untrained=False)
    assert {r["model"] for r in pilot} == {"alexnet", "resnet50.tv_in1k", "vgg16.tv_in1k",
                                          "convnext_tiny.fb_in1k",
                                          "vit_base_patch16_224.augreg_in1k"}


def test_data_root(monkeypatch, tmp_path):
    monkeypatch.setenv("FSDIM_DATA", str(tmp_path))
    assert ef.data_root() == tmp_path
    monkeypatch.delenv("FSDIM_DATA")
    assert ef.data_root() == ef.REPO / "data"


def _image_tree(root: Path, counts: dict[str, int]):
    for wnid, n in counts.items():
        (root / wnid).mkdir(parents=True)
        for i in range(n):
            (root / wnid / f"{wnid}_{i:03d}.JPEG").write_bytes(b"")
        (root / wnid / "notes.txt").write_text("not an image")


def test_build_image_list(tmp_path):
    _image_tree(tmp_path, {"n02": 5, "n01": 3, "n03": 8})
    concepts = np.array(["n03", "n01", "n02", "n09"])  # n09 has no folder
    paths, labels, dropped = ef.build_image_list(tmp_path, concepts, P=4, seed=0)
    assert dropped == ["n01", "n09"]
    assert labels == ["n03"] * 4 + ["n02"] * 4      # concept-list order
    assert all(p.suffix == ".JPEG" for p in paths)
    assert paths[4:] == sorted(paths[4:])            # sorted within a concept
    again, _, _ = ef.build_image_list(tmp_path, concepts, P=4, seed=0)
    other, _, _ = ef.build_image_list(tmp_path, concepts, P=4, seed=1)
    assert again == paths and other != paths


def test_main_list(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["extract_features.py", "--list", "--pilot", "--untrained"])
    ef.main()
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == f"{len(out) - 1} models"
    assert all(".untrained_s" in m for m in out[:-1])


def test_main_extracts_pixels_and_skips_existing(monkeypatch, tmp_path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    from PIL import Image
    rng = np.random.default_rng(0)
    for wnid in ("n01", "n02", "n03"):
        (tmp_path / "imagenet21k" / wnid).mkdir(parents=True)
        for i in range(3 if wnid != "n03" else 1):
            Image.fromarray(rng.integers(0, 256, (20, 24, 3), dtype=np.uint8)).save(
                tmp_path / "imagenet21k" / wnid / f"{wnid}_{i}.JPEG")
    np.save(tmp_path / "heldout_concepts.npy", np.array(["n01", "n02", "n03"]))
    monkeypatch.setenv("FSDIM_DATA", str(tmp_path))
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "0")  # no DataLoader worker processes
    argv = ["extract_features.py", "--models", "pixels", "--per-concept", "2", "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", argv)
    ef.main()
    fs = FeatureSet.load(tmp_path / "features" / "pixels.npz")
    assert fs.features.shape == (4, 3072)
    assert fs.meta["dropped_concepts"] == ["n03"] and fs.meta["per_concept"] == 2
    assert not list((tmp_path / "features").glob("*.tmp.npz"))
    ef.main()
    assert "pixels: exists, skipped" in capsys.readouterr().out


# ---------------------------------------------------------------- compute_results.py

def test_choose_images():
    image_ids = np.array([f"n{c:02d}/{i}" for c in range(3) for i in range(6)])
    concept_ids = np.array([f"n{c:02d}" for c in range(3) for _ in range(6)])
    dups = np.array(["n01/0", "n01/1", "n02/5"])
    chosen, dropped = cr.choose_images(image_ids, concept_ids, dups, per_concept=5, seed=0)
    assert dropped == ["n01"]
    assert len(chosen) == 10 and not set(chosen) & set(dups)
    assert chosen == sorted(chosen)
    # A concept's draw depends only on its own images, not on the others.
    alone, _ = cr.choose_images(image_ids[:6], concept_ids[:6], dups, per_concept=5, seed=0)
    assert alone == chosen[:5]


def test_find_duplicates():
    X = np.arange(12, dtype=np.float32).reshape(4, 3)
    X[3] = X[1]
    fs = FeatureSet(X, np.array(["a", "b", "c", "d"]), np.array(["n1"] * 4))
    np.testing.assert_array_equal(cr.find_duplicates(fs), ["d"])


def test_concept_means():
    values = np.array([1.0, 3.0, 10.0, 20.0, 5.0])
    labels = np.array(["b", "b", "a", "a", "c"])
    np.testing.assert_allclose(cr.concept_means(values, labels), [15.0, 2.0, 5.0])


def test_parallel_error_matrix_matches_serial():
    X, y = syn.gaussian_concepts(7, 20, [1.0] * 4, ambient=10, center_scale=3.0, seed=0)
    keys = [f"n{c:08d}" for c in range(7)]
    concepts = [X[y == c] for c in range(7)]
    serial = pairwise_error_matrix(concepts, 2, 3, seed=0, keys=keys)
    import multiprocessing as mp
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    with ctx.Pool(2, initializer=cr._init_worker, initargs=(concepts, keys)) as pool:
        par = cr.parallel_error_matrix(concepts, keys, 2, 3, 0, pool, n_parts=5)
    np.testing.assert_array_equal(par, serial)


MODELS = ["resnet50.tv_in1k", "alexnet", "resnet50.untrained_s0", "pixels"]
N_CONCEPTS, P_RAW, P = 6, 60, 55


def _fake_features(root: Path):
    """Same images for every model, two duplicate images (identical in every model)."""
    image_ids = np.array([f"n{c:08d}/img{i:03d}" for c in range(N_CONCEPTS)
                          for i in range(P_RAW)])
    concept_ids = np.array([f"n{c:08d}" for c in range(N_CONCEPTS) for _ in range(P_RAW)])
    for k, name in enumerate(MODELS):
        X, _ = syn.gaussian_concepts(N_CONCEPTS, P_RAW, np.arange(1, 9.0) ** -1.0,
                                     ambient=16, center_scale=2.0 + k, seed=k)
        X[1], X[P_RAW + 7] = X[0], X[P_RAW + 3]
        FeatureSet(X.astype(np.float32), image_ids, concept_ids,
                   meta={"model": name}).save(root / "features" / f"{name}.npz")


def test_pipeline_end_to_end(tmp_path, capsys):
    _fake_features(tmp_path)
    cr.run_select(None, 0, tmp_path)
    assert "2 duplicate images" in capsys.readouterr().out
    assert not (tmp_path / "results" / "selection.json").exists()

    cr.run_select(P, 0, tmp_path)
    selection = json.loads((tmp_path / "results" / "selection.json").read_text())
    assert len(selection["image_ids"]) == N_CONCEPTS * P
    assert len(selection["duplicates"]) == 2 and selection["dropped_concepts"] == []
    assert not set(selection["duplicates"]) & set(selection["image_ids"])

    for name in MODELS:
        cr.run_model(name, selection, tmp_path, m_values=[1, 5], n_episodes=2, seed=0,
                     workers=2, overwrite=False)
    cr.run_model(MODELS[0], selection, tmp_path, [1, 5], 2, 0, 2, overwrite=False)
    assert f"{MODELS[0]}: exists, skipped" in capsys.readouterr().out

    rec = json.loads((tmp_path / "results" / "rows" / "alexnet.json").read_text())
    assert rec["n_images"] == N_CONCEPTS * P and rec["n_concepts"] == N_CONCEPTS
    assert rec["warnings"] == [] and rec["settings"]["n_episodes"] == 2
    errs = np.load(tmp_path / "results" / "errors" / "alexnet.npz")
    assert errs["m5"].shape == (N_CONCEPTS, N_CONCEPTS)
    per = np.load(tmp_path / "results" / "per_concept" / "alexnet.npz")
    assert per["pr"].shape == (N_CONCEPTS,)
    assert per["pr"].mean() == pytest.approx(rec["pr_concept"])

    cr.run_combine(tmp_path)
    res = an.load_results(tmp_path / "results" / "results.csv")
    assert list(res["model"]) == sorted(MODELS)
    by = {m: i for i, m in enumerate(res["model"])}
    assert res["floor"][by["pixels"]] and res["untrained"][by["resnet50.untrained_s0"]]
    assert res["imagenet1k_top1"][by["alexnet"]] == pytest.approx(56.522)
    assert np.isnan(res["imagenet1k_top1"][by["resnet50.untrained_s0"]])
    assert an.dimension_columns(res) == [
        "pr_concept", "pr_pooled", "id_concept_k10", "id_concept_k20", "id_concept_k50",
        "id_pooled_k10", "id_pooled_k20", "id_pooled_k50", "id_pooled_k100"]
    assert an.accuracy_columns(res) == ["acc_m1", "acc_m5"]
    for col in an.dimension_columns(res) + an.accuracy_columns(res):
        assert np.isfinite(res[col]).all(), col
    assert ((res["acc_m5"] > 0.5) & (res["acc_m5"] <= 1)).all()
    assert (res["acc_m5"] >= res["acc_m1"]).all()
    assert an.model_mask(res, "trained").sum() == 2
    assert an.model_mask(res, "untrained").sum() == 1
