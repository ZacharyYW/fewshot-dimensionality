import numpy as np

from fsdim.concepts import list_images, sample_images, subsample_concepts


def test_list_images_sorted_and_filtered(tmp_path):
    for name in ["b.JPEG", "a.jpeg", "c.txt", "d.png"]:
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in list_images(tmp_path)] == ["a.jpeg", "b.JPEG", "d.png"]


def test_sample_images_seeded_sorted_and_capped(tmp_path):
    files = [tmp_path / f"{i:03d}.jpeg" for i in range(50)]
    a, b = sample_images(files, 10, seed=0), sample_images(files, 10, seed=0)
    assert a == b and len(a) == 10 and a == sorted(a)
    assert sample_images(files, 100, seed=0) == files


def test_subsample_concepts_keeps_list_order():
    wnids = np.array([f"n{i:08d}" for i in range(100)])
    sub = subsample_concepts(wnids, 10, seed=0)
    assert len(sub) == 10 and list(sub) == sorted(sub)
