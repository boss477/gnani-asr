import pytest

from asreval.splits import SplitLeakError, assert_disjoint, assign_splits, load, load_or_create


def test_forty_sixty_by_recording_and_deterministic():
    recs = {f"r{i}": ["ta", "hi", "kn", "bn", "gu"][i % 5] for i in range(82)}
    s = assign_splits(recs, 0.4)
    tune = sum(v == "tune" for v in s.values())
    assert abs(tune - 0.4 * 82) <= 1
    assert s == assign_splits(recs, 0.4)
    for lang in "ta hi kn bn gu".split():  # every language has both splits
        vals = {s[r] for r, l in recs.items() if l == lang}
        assert vals == {"tune", "test"}


def test_frozen_split_never_changes(tmp_path):
    p = tmp_path / "splits.json"
    first = load_or_create(p, {"a": "ta", "b": "ta", "c": "ta"}, 0.4)
    again = load_or_create(p, {"a": "ta", "b": "ta", "c": "ta", "d": "hi"}, 0.9, salt="other")
    assert {k: again[k] for k in first} == first
    assert "d" in load(p)


def test_leak_detection():
    assert_disjoint(["a"], ["b"])
    with pytest.raises(SplitLeakError):
        assert_disjoint(["a", "b"], ["b"])
