import csv

import pytest

from damlevel.__main__ import check_session, main
from damlevel.dataset import GroundTruth, Label, Session
from damlevel.evaluate import FrameResult, evaluate, evaluate_alarm
from damlevel.methods import get_method
from damlevel.synth import make_synthetic_session


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    make_synthetic_session(root / "synth01", duration=10, fps=10, size=(240, 320), px_per_cm=6)
    return root


def _frames(levels, dt=1.0, proc_ms=0.0):
    return [FrameResult(i, i * dt, None, v, proc_ms, "x") for i, v in enumerate(levels)]


def test_alarm_ok_delay_includes_processing():
    gt = GroundTruth([Label(0, 0), Label(10, 10)])
    res = evaluate_alarm(_frames([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], proc_ms=500), gt, 5)
    assert res.status == "ok"
    assert res.delay_sec == pytest.approx(0.5)


def test_alarm_confirm_frames_and_statuses():
    gt = GroundTruth([Label(0, 0), Label(10, 10)])
    preds = [0, 0, 9, 0, 0, 6, 7, 8, 9, 10, 10]
    assert evaluate_alarm(_frames(preds), gt, 5, confirm_frames=1).status == "early"
    r = evaluate_alarm(_frames(preds), gt, 5, confirm_frames=3)
    assert r.status == "ok" and r.delay_sec == pytest.approx(2.0)
    assert evaluate_alarm(_frames([0] * 11), gt, 5).status == "missed"
    assert evaluate_alarm(_frames([0] * 5 + [9] * 6), gt, 5, max_delay_sec=0.5).status == "ok"
    gt_flat = GroundTruth([Label(0, 0), Label(10, 1)])
    assert evaluate_alarm(_frames([9] * 11), gt_flat, 5).status == "false_alarm"
    assert evaluate_alarm(_frames([0] * 11), gt_flat, 5).status == "no_event"


def test_oracle_is_perfect_on_synthetic(synth, tmp_path):
    s = Session(list(synth.iterdir())[0])
    assert check_session(s) == []
    reps = evaluate([get_method("oracle")], [s], tmp_path)
    r = reps[0]
    assert r.error.mae == pytest.approx(0, abs=1e-6)
    assert r.coverage == 1.0
    assert r.alarm.status == "ok" and r.alarm.delay_sec < 0.2
    assert r.passed
    assert set(r.by_condition) == {"indoor_light", "dim", "reflection"}
    assert (tmp_path / "summary.csv").exists()


def test_noisy_oracle_metrics_scale_with_noise(synth, tmp_path):
    s = Session(list(synth.iterdir())[0])
    small = evaluate([get_method("noisy_oracle", noise_cm=0.5)], [s], tmp_path / "a")[0]
    big = evaluate([get_method("noisy_oracle", noise_cm=8, drop_rate=0.3, lag_sec=3)], [s], tmp_path / "b")[0]
    assert small.error.mae < big.error.mae
    assert big.coverage < 1.0
    assert not big.passed


def test_cli_evaluate_and_check(synth, tmp_path, capsys):
    out = tmp_path / "res"
    rc = main(["evaluate", str(synth), "--methods", "oracle", "noisy_oracle",
               "--method-arg", "noisy_oracle.noise_cm=1", "--out", str(out)])
    assert rc == 0
    rows = list(csv.DictReader(open(out / "summary.csv", encoding="utf-8")))
    assert [r["method"] for r in rows] == ["oracle", "noisy_oracle"]
    assert main(["check", str(synth)]) == 0
    assert "OK" in capsys.readouterr().out


def test_import_video_creates_session(synth, tmp_path):
    from damlevel.record import import_video

    src = list(synth.iterdir())[0] / "video.mp4"
    s = import_video(src, tmp_path / "imp")
    times = s.load_frame_times()
    assert times[0] == 0 and len(times) == 101
    assert s.load_meta().source == "phone_import"


def test_record_from_video_file_source(synth, tmp_path):
    from damlevel.record import record

    src = list(synth.iterdir())[0] / "video.mp4"
    s = record(tmp_path / "rec", source=str(src), show=False)
    assert s.video_path.exists()
    assert len(s.load_frame_times()) == 101
    assert s.load_meta().width == 320
