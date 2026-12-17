import pytest

from damlevel.dataset import GroundTruth, Label, Session, SessionMeta, list_sessions


def test_labels_roundtrip_sorted(tmp_path):
    s = Session(tmp_path / "s1")
    s.save_meta(SessionMeta(session_id="s1", conditions=["daylight"]))
    s.save_labels([Label(5, 12.5, "dim", "메모"), Label(0, 3)])
    labels = s.load_labels()
    assert [l.t_sec for l in labels] == [0, 5]
    assert labels[1].condition == "dim" and labels[1].note == "메모"
    assert list_sessions(tmp_path)[0].path.name == "s1"


def test_interpolation_and_range():
    gt = GroundTruth([Label(0, 0), Label(10, 10), Label(20, 10)])
    assert gt.level_at(5) == pytest.approx(5)
    assert gt.level_at(15) == pytest.approx(10)
    assert gt.level_at(-1) is None and gt.level_at(21) is None


def test_first_crossing_interpolated():
    gt = GroundTruth([Label(0, 0), Label(10, 10), Label(20, 30)])
    assert gt.first_crossing(5) == pytest.approx(5)
    assert gt.first_crossing(20) == pytest.approx(15)
    assert gt.first_crossing(0) == pytest.approx(0)
    assert gt.first_crossing(31) is None


def test_condition_falls_back_to_meta():
    gt = GroundTruth([Label(0, 1), Label(5, 2, "reflection"), Label(10, 3)], default_conditions=["daylight"])
    assert gt.condition_at(1) == "daylight"
    assert gt.condition_at(6) == "reflection"
    assert gt.condition_at(10) == "reflection"


def test_empty_labels_raise():
    with pytest.raises(ValueError):
        GroundTruth([])


def test_meta_keeps_unknown_keys(tmp_path):
    m = SessionMeta.from_dict({"session_id": "x", "mystery": 1})
    assert "mystery" in m.notes
