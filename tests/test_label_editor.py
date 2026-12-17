from damlevel.label import LabelEditor
from damlevel.record import parse_live_entry


def test_add_overwrite_delete_navigate():
    ed = LabelEditor()
    ed.add(1.0, 5)
    ed.add(3.0, 7)
    ed.add(1.004, 6)  # 같은 시각이면 덮어씀
    assert [(l.t_sec, l.level_cm) for l in ed.labels] == [(1.004, 6), (3.0, 7)]
    assert ed.next_after(1.5).t_sec == 3.0
    assert ed.prev_before(3.0).t_sec == 1.004
    assert ed.interpolated(2.0) is not None
    assert ed.delete_near(2.9).level_cm == 7
    assert ed.delete_near(10) is None


def test_parse_live_entry():
    label, cond, _ = parse_live_entry("12.5 물 붓는 중", "daylight")
    assert label.level_cm == 12.5 and label.note == "물 붓는 중" and label.condition == "daylight"
    label, cond, _ = parse_live_entry("c reflection", "daylight")
    assert label is None and cond == "reflection"
    label, cond, msg = parse_live_entry("abc", "dim")
    assert label is None and cond == "dim" and "무시" in msg


def test_label_gui_key_flow(tmp_path, monkeypatch):
    """GUI 없이 키 입력을 흉내 내서 라벨 도구가 라벨을 저장하는지 본다."""
    import damlevel.label as lab
    from damlevel.synth import make_synthetic_session

    s = make_synthetic_session(tmp_path / "s", duration=3, fps=10, size=(120, 160))
    s.save_labels([])
    keys = iter([ord("e"), ord("l"), ord("l"), ord("e"), ord("a"), ord("x"), ord("L"), ord("e"), ord("q")])
    answers = iter(["4.5 시작", "6", "8"])
    for name in ("namedWindow", "setMouseCallback", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(lab.cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(lab.cv2, "waitKey", lambda *a: next(keys))
    monkeypatch.setattr(lab, "_prompt", lambda *_: next(answers))
    lab.run_label_gui(s.path)
    labels = s.load_labels()
    assert [(l.t_sec, l.level_cm) for l in labels] == [(0.0, 4.5), (3.0, 8.0)]
    assert labels[0].note == "시작"
