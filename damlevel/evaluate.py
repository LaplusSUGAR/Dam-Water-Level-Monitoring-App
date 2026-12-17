"""인식 방법 평가: 수위 오차와 알람 지연을 같은 기준으로 잰다.

지표
- 수위 오차: 정답이 있는 프레임에서 |예측 - 정답|의 평균(MAE), RMSE, 95백분위, 최대, 편향,
  허용오차(기본 ±5cm) 안에 든 비율, 측정 성공률(None이 아닌 비율). 조건(조명·반사)별로도 나눈다.
- 처리 지연: 프레임 한 장 처리에 걸린 시간(ms)의 평균·95백분위·최대.
- 알람 지연: 정답 수위가 기준값에 닿은 시각 → 예측이 기준값 이상을 `confirm_frames`번 연속
  낸 프레임의 시각 + 그 프레임 처리 시간. 음수면 정답보다 먼저 울린 것(조기 알람).
  정답이 기준에 닿지 않았는데 울리면 오경보, 닿았는데 안 울리면 미탐.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .dataset import GroundTruth, Session
from .methods import Method
from .video import iter_frames

DEFAULT_TOL_CM = 5.0
DEFAULT_MAX_ALARM_DELAY_SEC = 10.0


@dataclass
class FrameResult:
    frame: int
    t_sec: float
    gt_cm: float | None
    pred_cm: float | None
    proc_ms: float
    condition: str


@dataclass
class AlarmResult:
    threshold_cm: float | None
    gt_cross_sec: float | None = None
    alarm_sec: float | None = None       # 알람이 실제로 울린 시각 (처리 시간 포함)
    delay_sec: float | None = None       # alarm_sec - gt_cross_sec
    status: str = "no_threshold"         # ok | late | early | missed | false_alarm | no_event | no_threshold


@dataclass
class ErrorStats:
    n: int = 0
    mae: float | None = None
    rmse: float | None = None
    p95_abs: float | None = None
    max_abs: float | None = None
    bias: float | None = None
    within_tol: float | None = None


@dataclass
class SessionReport:
    method: str
    session: str
    frames: int
    frames_with_gt: int
    coverage: float | None
    error: ErrorStats
    by_condition: dict[str, ErrorStats]
    proc_ms_mean: float | None
    proc_ms_p95: float | None
    proc_ms_max: float | None
    alarm: AlarmResult
    tol_cm: float
    max_alarm_delay_sec: float
    passed: bool | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def error_stats(gt: np.ndarray, pred: np.ndarray, tol_cm: float) -> ErrorStats:
    if len(gt) == 0:
        return ErrorStats()
    err = pred - gt
    ae = np.abs(err)
    return ErrorStats(
        n=int(len(err)),
        mae=float(ae.mean()),
        rmse=float(math.sqrt(float((err ** 2).mean()))),
        p95_abs=float(np.percentile(ae, 95)),
        max_abs=float(ae.max()),
        bias=float(err.mean()),
        within_tol=float((ae <= tol_cm).mean()),
    )


def evaluate_alarm(
    results: list[FrameResult],
    gt: GroundTruth,
    threshold_cm: float | None,
    confirm_frames: int = 1,
    max_delay_sec: float = DEFAULT_MAX_ALARM_DELAY_SEC,
) -> AlarmResult:
    if threshold_cm is None:
        return AlarmResult(threshold_cm=None)
    res = AlarmResult(threshold_cm=threshold_cm)
    # 평가 구간(정답이 있는 구간) 안에서만 본다
    in_range = [r for r in results if gt.covers(r.t_sec)]
    res.gt_cross_sec = gt.first_crossing(threshold_cm)

    streak = 0
    for r in in_range:
        if r.pred_cm is not None and r.pred_cm >= threshold_cm:
            streak += 1
            if streak >= max(confirm_frames, 1):
                res.alarm_sec = r.t_sec + r.proc_ms / 1000.0
                break
        else:
            streak = 0

    if res.gt_cross_sec is None:
        res.status = "false_alarm" if res.alarm_sec is not None else "no_event"
        return res
    if res.alarm_sec is None:
        res.status = "missed"
        return res
    res.delay_sec = res.alarm_sec - res.gt_cross_sec
    if res.delay_sec < 0:
        res.status = "early"
    elif res.delay_sec <= max_delay_sec:
        res.status = "ok"
    else:
        res.status = "late"
    return res


def run_method(method: Method, session: Session, stride: int = 1) -> list[FrameResult]:
    meta = session.load_meta()
    gt = session.ground_truth()
    method.reset(session, meta)
    out: list[FrameResult] = []
    for idx, t, frame in iter_frames(session, stride=stride):
        t0 = time.perf_counter()
        pred = method.process(frame, t)
        proc_ms = (time.perf_counter() - t0) * 1000.0
        if pred is not None and not math.isfinite(pred):
            pred = None
        out.append(FrameResult(idx, t, gt.level_at(t), None if pred is None else float(pred), proc_ms,
                               gt.condition_at(t)))
    return out


def summarize(
    method_name: str,
    session: Session,
    results: list[FrameResult],
    tol_cm: float = DEFAULT_TOL_CM,
    threshold_cm: float | None = None,
    confirm_frames: int = 1,
    max_alarm_delay_sec: float = DEFAULT_MAX_ALARM_DELAY_SEC,
) -> SessionReport:
    meta = session.load_meta()
    gt = session.ground_truth()
    if threshold_cm is None:
        threshold_cm = meta.alarm_threshold_cm

    with_gt = [r for r in results if r.gt_cm is not None]
    scored = [r for r in with_gt if r.pred_cm is not None]
    g = np.array([r.gt_cm for r in scored], dtype=float)
    p = np.array([r.pred_cm for r in scored], dtype=float)

    by_cond: dict[str, ErrorStats] = {}
    for cond in sorted({r.condition for r in scored}):
        sub = [r for r in scored if r.condition == cond]
        by_cond[cond] = error_stats(np.array([r.gt_cm for r in sub]), np.array([r.pred_cm for r in sub]), tol_cm)

    proc = np.array([r.proc_ms for r in results], dtype=float)
    alarm = evaluate_alarm(results, gt, threshold_cm, confirm_frames, max_alarm_delay_sec)

    rep = SessionReport(
        method=method_name,
        session=session.path.name,
        frames=len(results),
        frames_with_gt=len(with_gt),
        coverage=(len(scored) / len(with_gt)) if with_gt else None,
        error=error_stats(g, p, tol_cm),
        by_condition=by_cond,
        proc_ms_mean=float(proc.mean()) if len(proc) else None,
        proc_ms_p95=float(np.percentile(proc, 95)) if len(proc) else None,
        proc_ms_max=float(proc.max()) if len(proc) else None,
        alarm=alarm,
        tol_cm=tol_cm,
        max_alarm_delay_sec=max_alarm_delay_sec,
    )
    if not with_gt:
        rep.notes.append("정답 구간과 겹치는 프레임이 없습니다.")
    # 통과 판정: 오차 95백분위가 허용오차 안 + 알람이 제때(또는 이벤트 없음 & 오경보 없음)
    if rep.error.p95_abs is not None:
        err_ok = rep.error.p95_abs <= tol_cm
        alarm_ok = alarm.status in ("ok", "early", "no_event", "no_threshold")
        rep.passed = bool(err_ok and alarm_ok)
    return rep


def save_predictions(results: list[FrameResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_sec", "gt_cm", "pred_cm", "abs_err_cm", "proc_ms", "condition"])
        for r in results:
            err = abs(r.pred_cm - r.gt_cm) if (r.pred_cm is not None and r.gt_cm is not None) else None
            w.writerow([
                r.frame, f"{r.t_sec:.4f}",
                "" if r.gt_cm is None else f"{r.gt_cm:.3f}",
                "" if r.pred_cm is None else f"{r.pred_cm:.3f}",
                "" if err is None else f"{err:.3f}",
                f"{r.proc_ms:.3f}", r.condition,
            ])


SUMMARY_COLUMNS = [
    "method", "session", "passed", "coverage", "mae", "rmse", "p95_abs", "max_abs", "bias", "within_tol",
    "proc_ms_mean", "proc_ms_p95", "alarm_status", "alarm_delay_sec", "threshold_cm",
]


def _row(rep: SessionReport) -> dict:
    return {
        "method": rep.method,
        "session": rep.session,
        "passed": rep.passed,
        "coverage": rep.coverage,
        "mae": rep.error.mae,
        "rmse": rep.error.rmse,
        "p95_abs": rep.error.p95_abs,
        "max_abs": rep.error.max_abs,
        "bias": rep.error.bias,
        "within_tol": rep.error.within_tol,
        "proc_ms_mean": rep.proc_ms_mean,
        "proc_ms_p95": rep.proc_ms_p95,
        "alarm_status": rep.alarm.status,
        "alarm_delay_sec": rep.alarm.delay_sec,
        "threshold_cm": rep.alarm.threshold_cm,
    }


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "PASS" if v else "FAIL"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def write_summary(reports: list[SessionReport], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "summary.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        w.writeheader()
        for rep in reports:
            w.writerow({k: _fmt(v) for k, v in _row(rep).items()})
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump([r.to_dict() for r in reports], f, ensure_ascii=False, indent=2)
    return path


def format_table(reports: list[SessionReport]) -> str:
    cols = ["method", "session", "passed", "coverage", "mae", "p95_abs", "max_abs", "within_tol",
            "proc_ms_p95", "alarm_status", "alarm_delay_sec"]
    rows = [[_fmt(_row(r)[c]) for c in cols] for r in reports]
    widths = [max(len(c), *(len(row[i]) for row in rows)) if rows else len(c) for i, c in enumerate(cols)]
    lines = ["  ".join(c.ljust(widths[i]) for i, c in enumerate(cols))]
    lines.append("  ".join("-" * w for w in widths))
    for row in rows:
        lines.append("  ".join(v.ljust(widths[i]) for i, v in enumerate(row)))
    return "\n".join(lines)


def evaluate(
    methods: list[Method],
    sessions: list[Session],
    out_dir: str | Path,
    tol_cm: float = DEFAULT_TOL_CM,
    threshold_cm: float | None = None,
    confirm_frames: int = 1,
    max_alarm_delay_sec: float = DEFAULT_MAX_ALARM_DELAY_SEC,
    stride: int = 1,
) -> list[SessionReport]:
    out_dir = Path(out_dir)
    reports = []
    for m in methods:
        for s in sessions:
            results = run_method(m, s, stride=stride)
            rep = summarize(m.name, s, results, tol_cm, threshold_cm, confirm_frames, max_alarm_delay_sec)
            save_predictions(results, out_dir / m.name / s.path.name / "predictions.csv")
            with open(out_dir / m.name / s.path.name / "report.json", "w", encoding="utf-8") as f:
                json.dump(rep.to_dict(), f, ensure_ascii=False, indent=2)
            reports.append(rep)
    write_summary(reports, out_dir)
    return reports
