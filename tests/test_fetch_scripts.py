"""Tests for the data fetch scripts on small fake inputs (no network, no real data)."""

import importlib.util
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_shard(path, samples):
    """samples: list of (key, class_index, wnid_in_json or None)."""
    with tarfile.open(path, "w") as tar:
        for key, cls, json_wnid in samples:
            files = {"jpg": f"img-{key}".encode(), "cls": str(cls).encode()}
            if json_wnid:
                files["json"] = json.dumps({"filename": f"{json_wnid}_{key}.JPEG"}).encode()
            for ext, data in files.items():
                info = tarfile.TarInfo(f"{key}.{ext}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))


INDEX = ["n00000001", "n00000002", "n00000003"]


def test_process_shard_keeps_wanted_and_caps(tmp_path):
    fi = _load("fetch_imagenet21k")
    shard = tmp_path / "s.tar"
    _fake_shard(shard, [("a", 0, None), ("b", 1, None), ("c", 0, None),
                        ("d", 0, None), ("e", 2, None)])
    counts = defaultdict(int)
    rows = fi.process_shard(shard, "s.tar", {"n00000001", "n00000003"}, counts,
                            per_concept=2, out_dir=tmp_path / "out", index_to_wnid=INDEX)
    assert dict(counts) == {"n00000001": 2, "n00000003": 1}  # capped at 2, unwanted skipped
    assert [r[1] for r in rows] == ["n00000001/a.jpeg", "n00000001/c.jpeg", "n00000003/e.jpeg"]
    assert (tmp_path / "out" / "n00000001" / "a.jpeg").read_bytes() == b"img-a"
    assert not (tmp_path / "out" / "n00000002").exists()


def test_process_shard_is_deterministic(tmp_path):
    fi = _load("fetch_imagenet21k")
    shard = tmp_path / "s.tar"
    _fake_shard(shard, [(k, 0, None) for k in "abcdef"])
    runs = []
    for out in ("o1", "o2"):
        rows = fi.process_shard(shard, "s.tar", {"n00000001"}, defaultdict(int), 3,
                                tmp_path / out, INDEX)
        runs.append([r[1] for r in rows])
    assert runs[0] == runs[1] == ["n00000001/a.jpeg", "n00000001/b.jpeg", "n00000001/c.jpeg"]


def test_label_mismatch_with_json_raises(tmp_path):
    fi = _load("fetch_imagenet21k")
    shard = tmp_path / "s.tar"
    _fake_shard(shard, [("a", 0, "n00000002")])  # .cls says index 0, .json says another wnid
    with pytest.raises(ValueError):
        fi.process_shard(shard, "s.tar", {"n00000001"}, defaultdict(int), 5, tmp_path, INDEX)


def test_label_consistent_json_passes(tmp_path):
    fi = _load("fetch_imagenet21k")
    shard = tmp_path / "s.tar"
    _fake_shard(shard, [("a", 1, "n00000002")])
    counts = defaultdict(int)
    fi.process_shard(shard, "s.tar", {"n00000002"}, counts, 5, tmp_path / "out", INDEX)
    assert counts["n00000002"] == 1


def test_nsd_select_and_write(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("PIL")
    nsd = _load("fetch_nsd")
    csv_path = tmp_path / "info.csv"
    csv_path.write_text(
        ",cocoId,cocoSplit,cropBox,nsdId,shared1000\n"
        '0,11,val2017,"(0, 0, 0, 0)",2,True\n'
        '1,12,val2017,"(0, 0, 0, 0)",0,False\n'
        '2,13,val2017,"(0, 0, 0, 0)",1,True\n'
    )
    rows = nsd.select_shared1000(csv_path)
    assert [int(r["nsdId"]) for r in rows] == [1, 2]  # only shared, sorted by nsdId

    brick = np.arange(3 * 4 * 4 * 3, dtype=np.uint8).reshape(3, 4, 4, 3)
    with h5py.File(tmp_path / "s.h5", "w") as h:
        h[nsd.HDF5_KEY] = brick
    with h5py.File(tmp_path / "s.h5", "r") as h:
        assert nsd.write_images(h, rows, tmp_path / "img") == 2
        assert nsd.write_images(h, rows, tmp_path / "img") == 0  # resumable: nothing rewritten

    from PIL import Image
    np.testing.assert_array_equal(np.asarray(Image.open(tmp_path / "img" / "nsd00002.png")), brick[2])
