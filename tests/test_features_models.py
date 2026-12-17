"""Tests for model loading and feature extraction in fsdim.features (CPU, no downloads).

Need the features extra (uv sync --extra features); skipped otherwise. Only untrained models
and the pixel floor are run, so no weights are downloaded.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _inventory():
    spec = importlib.util.spec_from_file_location("extract_features",
                                                  SCRIPTS / "extract_features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_inventory()


torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from fsdim.features import (PIXEL_SIZE, PIXELS, TORCHVISION_WEIGHTS,  # noqa: E402
                            _build_model, extract_features, parse_model_name)


def _images(folder: Path, n_per_concept=2, concepts=("n001", "n002"), size=(40, 30)):
    """Small random PNG images in wnid folders; returns (paths, concept_ids)."""
    rng = np.random.default_rng(0)
    paths, labels = [], []
    for c in concepts:
        (folder / c).mkdir(parents=True, exist_ok=True)
        for i in range(n_per_concept):
            p = folder / c / f"img{i}.png"
            Image.fromarray(rng.integers(0, 256, (*size[::-1], 3), dtype=np.uint8)).save(p)
            paths.append(p)
            labels.append(c)
    return paths, labels


def test_inventory_widths_match_models():
    """Every timm row's output width (built on the meta device: no memory, no download)."""
    import timm
    for row in _inventory():
        name, width = row["model"], row["penultimate_width"]
        arch, _, _ = parse_model_name(name)
        if arch in TORCHVISION_WEIGHTS or arch == PIXELS or not width:
            continue  # torchvision models tested below; CLIP width not listed
        with torch.device("meta"):
            model = timm.create_model(arch, pretrained=False, num_classes=0)
            out = model(torch.empty(1, 3, 224, 224))
        assert out.shape[1] == int(width), name


@pytest.mark.parametrize("arch, width", [("alexnet", 4096), ("googlenet", 1024),
                                         ("mobilenet_v2", 1280)])
def test_torchvision_untrained_penultimate_width(arch, width):
    model, transform, meta = _build_model(f"{arch}.untrained_s0")
    with torch.inference_mode():
        out = model(torch.zeros(2, 3, 224, 224))
    assert out.shape == (2, width)
    assert meta["pretrained"] is False and meta["init_seed"] == 0
    assert meta["library"] == "torchvision" and meta["weights"] is None


def test_untrained_init_is_seeded():
    x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(0))

    def run(name):
        model, _, _ = _build_model(name)
        with torch.inference_mode():
            return model(x).numpy()

    a, b, c = run("resnet18.untrained_s0"), run("resnet18.untrained_s0"), run("resnet18.untrained_s1")
    assert a.shape == (2, 512)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_pixels_extraction(tmp_path):
    paths, labels = _images(tmp_path)
    fs = extract_features(PIXELS, paths, labels, batch_size=3, device="cpu", num_workers=0)
    assert fs.features.shape == (4, 3 * PIXEL_SIZE**2)
    assert fs.features.dtype == np.float32
    assert fs.features.min() >= 0 and fs.features.max() <= 1
    np.testing.assert_array_equal(fs.image_ids, [f"{p.parent.name}/{p.name}" for p in paths])
    np.testing.assert_array_equal(fs.concept_ids, labels)
    assert fs.meta["model"] == PIXELS and fs.meta["n_images"] == 4
    assert fs.meta["feature_width"] == 3 * PIXEL_SIZE**2
    for key in ("layer", "preprocessing", "versions", "device", "init_seed", "weights"):
        assert key in fs.meta


def test_extraction_keeps_input_order(tmp_path):
    """Rows follow image_paths, whatever the batch size."""
    paths, labels = _images(tmp_path, n_per_concept=3)
    fs = extract_features(PIXELS, paths, labels, batch_size=4, device="cpu", num_workers=0)
    rev = extract_features(PIXELS, paths[::-1], labels[::-1], batch_size=1, device="cpu",
                           num_workers=0)
    np.testing.assert_array_equal(rev.features, fs.features[::-1])
    np.testing.assert_array_equal(rev.image_ids, fs.image_ids[::-1])


def test_untrained_model_extraction_and_saved_roundtrip(tmp_path):
    from fsdim.features import FeatureSet
    paths, labels = _images(tmp_path)
    fs = extract_features("resnet18.untrained_s0", paths, labels, batch_size=2, device="cpu",
                          num_workers=0)
    assert fs.features.shape == (4, 512)
    assert fs.meta["pretrained"] is False and fs.meta["layer"].startswith("penultimate")
    fs.save(tmp_path / "out.npz")
    back = FeatureSet.load(tmp_path / "out.npz")
    np.testing.assert_array_equal(back.features, fs.features)
    assert back.meta == fs.meta


def test_extraction_rejects_bad_arguments(tmp_path):
    paths, labels = _images(tmp_path)
    with pytest.raises(ValueError):
        extract_features(PIXELS, paths, labels, layer="block3", device="cpu")
    with pytest.raises(ValueError):
        extract_features(PIXELS, paths, labels[:-1], device="cpu")
