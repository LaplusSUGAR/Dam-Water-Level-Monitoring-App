"""세션(촬영 1회) 데이터 형식.

세션 폴더 구조::

    data/<session_id>/
        video.mp4      촬영 영상 (오버레이 없는 원본)
        meta.json      촬영 조건 (카메라, 조명, 반사, 눈금자 정보 등)
        frames.csv     (선택) 프레임별 실제 촬영 시각. 웹캠 녹화 도구가 만든다.
        labels.csv     정답 수위. t_sec, level_cm, condition, note

정답 수위는 라벨 사이를 선형 보간한다. 첫 라벨 이전과 마지막 라벨 이후는
정답이 없는 구간으로 보고 평가에서 뺀다.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

VIDEO_NAME = "video.mp4"
META_NAME = "meta.json"
FRAMES_NAME = "frames.csv"
LABELS_NAME = "labels.csv"

LABEL_FIELDS = ["t_sec", "level_cm", "condition", "note"]

# 조명·반사 조건 태그. 자유롭게 늘려도 되지만, 비교가 쉽도록 가능하면 이 목록을 쓴다.
KNOWN_CONDITIONS = [
    "daylight",      # 자연광(낮)
    "indoor_light",  # 실내 조명
    "dim",           # 어두움
    "backlight",     # 역광
    "reflection",    # 수면 반사가 심함
    "glare",         # 직사광/조명 눈부심
    "turbid",        # 탁한 물
    "ripple",        # 물결
    "night_ir",      # 야간/적외선
]


@dataclass
class SessionMeta:
    session_id: str
    camera: str = ""                 # 예: "logitech c920", "galaxy s23 후면"
    source: str = ""                 # "webcam:0", "phone_import", "synthetic" 등
    fps: float = 0.0
    width: int = 0
    height: int = 0
    container: str = ""              # 예: "투명 페트병 2L", "플라스틱 양동이"
    ruler: str = ""                  # 예: "30cm 자, 0cm가 바닥"
    ruler_zero_note: str = ""        # 0cm 기준이 어디인지
    camera_distance_cm: float | None = None
    camera_angle_deg: float | None = None  # 수면 기준 내려다보는 각도 (0 = 수평)
    conditions: list[str] = field(default_factory=list)  # 세션 기본 조건
    alarm_threshold_cm: float | None = None  # 이 세션에서 쓸 알람 기준값
    recorded_at: str = ""            # ISO 시각
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SessionMeta":
        known = {f for f in cls.__dataclass_fields__}
        extra = {k: v for k, v in d.items() if k not in known}
        obj = cls(**{k: v for k, v in d.items() if k in known})
        if extra:
            obj.notes = (obj.notes + "\n" if obj.notes else "") + json.dumps(extra, ensure_ascii=False)
        return obj


@dataclass
class Label:
    t_sec: float
    level_cm: float
    condition: str = ""
    note: str = ""


class Session:
    """세션 폴더 하나를 읽고 쓴다."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    # ---- 경로 ----
    @property
    def video_path(self) -> Path:
        return self.path / VIDEO_NAME

    @property
    def meta_path(self) -> Path:
        return self.path / META_NAME

    @property
    def frames_path(self) -> Path:
        return self.path / FRAMES_NAME

    @property
    def labels_path(self) -> Path:
        return self.path / LABELS_NAME

    # ---- meta ----
    def load_meta(self) -> SessionMeta:
        with open(self.meta_path, encoding="utf-8") as f:
            return SessionMeta.from_dict(json.load(f))

    def save_meta(self, meta: SessionMeta) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(meta.to_dict(), f, ensure_ascii=False, indent=2)

    # ---- frames ----
    def load_frame_times(self) -> np.ndarray | None:
        """frames.csv가 있으면 프레임별 시각(초)을 돌려준다."""
        if not self.frames_path.exists():
            return None
        times = []
        with open(self.frames_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                times.append(float(row["t_sec"]))
        return np.asarray(times, dtype=float)

    def save_frame_times(self, times: list[float]) -> None:
        with open(self.frames_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "t_sec"])
            for i, t in enumerate(times):
                w.writerow([i, f"{t:.4f}"])

    # ---- labels ----
    def load_labels(self) -> list[Label]:
        if not self.labels_path.exists():
            return []
        labels = []
        with open(self.labels_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if not row.get("t_sec") or not row.get("level_cm"):
                    continue
                labels.append(
                    Label(
                        t_sec=float(row["t_sec"]),
                        level_cm=float(row["level_cm"]),
                        condition=(row.get("condition") or "").strip(),
                        note=(row.get("note") or "").strip(),
                    )
                )
        labels.sort(key=lambda l: l.t_sec)
        return labels

    def save_labels(self, labels: list[Label]) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        labels = sorted(labels, key=lambda l: l.t_sec)
        with open(self.labels_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
            w.writeheader()
            for l in labels:
                w.writerow(
                    {
                        "t_sec": f"{l.t_sec:.3f}",
                        "level_cm": f"{l.level_cm:g}",
                        "condition": l.condition,
                        "note": l.note,
                    }
                )

    def ground_truth(self) -> "GroundTruth":
        return GroundTruth(self.load_labels(), default_conditions=self.load_meta().conditions)


class GroundTruth:
    """라벨을 선형 보간해 임의 시각의 정답 수위를 준다."""

    def __init__(self, labels: list[Label], default_conditions: list[str] | None = None):
        if not labels:
            raise ValueError("정답 라벨이 없습니다. label 도구로 labels.csv를 먼저 만드세요.")
        labels = sorted(labels, key=lambda l: l.t_sec)
        self.labels = labels
        self.t = np.array([l.t_sec for l in labels], dtype=float)
        self.y = np.array([l.level_cm for l in labels], dtype=float)
        self.default_conditions = list(default_conditions or [])

    @property
    def t_start(self) -> float:
        return float(self.t[0])

    @property
    def t_end(self) -> float:
        return float(self.t[-1])

    def covers(self, t: float) -> bool:
        return self.t_start <= t <= self.t_end

    def level_at(self, t: float) -> float | None:
        if not self.covers(t):
            return None
        return float(np.interp(t, self.t, self.y))

    def condition_at(self, t: float) -> str:
        """t 이전 가장 가까운 라벨의 condition. 없으면 세션 기본 조건."""
        cond = ""
        for l in self.labels:
            if l.t_sec <= t and l.condition:
                cond = l.condition
            elif l.t_sec > t:
                break
        if cond:
            return cond
        return "+".join(self.default_conditions) if self.default_conditions else "unspecified"

    def first_crossing(self, threshold_cm: float) -> float | None:
        """정답 수위가 처음으로 threshold 이상이 되는 시각 (보간으로 정확히 계산)."""
        if self.y[0] >= threshold_cm:
            return self.t_start
        for i in range(1, len(self.t)):
            y0, y1 = self.y[i - 1], self.y[i]
            if y0 < threshold_cm <= y1:
                if y1 == y0:
                    return float(self.t[i])
                frac = (threshold_cm - y0) / (y1 - y0)
                return float(self.t[i - 1] + frac * (self.t[i] - self.t[i - 1]))
        return None


def list_sessions(root: str | Path) -> list[Session]:
    root = Path(root)
    if (root / META_NAME).exists():
        return [Session(root)]
    return sorted(
        (Session(p) for p in root.iterdir() if (p / META_NAME).exists()),
        key=lambda s: s.path.name,
    )
