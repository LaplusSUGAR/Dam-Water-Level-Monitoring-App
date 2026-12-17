"""합성(가짜) 세션 만들기.

카메라 없이도 도구 전체(라벨 읽기 → 평가)를 돌려 볼 수 있도록, 물통 + 눈금자 + 차오르는 물을
그린 영상과 정확한 정답 라벨을 만든다. 조명 어두워짐·수면 반사 구간도 넣는다.
실제 촬영 데이터를 대신하지는 않는다 (인식 방법의 최종 비교는 실제 영상으로).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .dataset import Label, Session, SessionMeta


def default_profile(duration: float) -> list[tuple[float, float]]:
    """(시각 초, 수위 cm) 꺾은선: 천천히 올랐다가 잠깐 멈추고 다시 오른 뒤 내려간다."""
    d = duration
    return [(0, 3.0), (0.3 * d, 10.0), (0.45 * d, 10.0), (0.75 * d, 22.0), (d, 15.0)]


def default_conditions(duration: float) -> list[tuple[float, str]]:
    d = duration
    return [(0, "indoor_light"), (0.4 * d, "dim"), (0.65 * d, "reflection")]


def make_synthetic_session(
    session_dir: str | Path,
    duration: float = 20.0,
    fps: float = 10.0,
    size: tuple[int, int] = (480, 640),   # (h, w)
    px_per_cm: float = 15.0,
    ruler_cm: int = 30,
    profile: list[tuple[float, float]] | None = None,
    conditions: list[tuple[float, str]] | None = None,
    label_every_sec: float = 1.0,
    alarm_threshold_cm: float | None = 20.0,
    seed: int = 0,
) -> Session:
    session = Session(session_dir)
    session.path.mkdir(parents=True, exist_ok=True)
    profile = profile or default_profile(duration)
    conditions = conditions or default_conditions(duration)
    pt = np.array([p[0] for p in profile], dtype=float)
    py = np.array([p[1] for p in profile], dtype=float)
    rng = np.random.default_rng(seed)
    h, w = size
    px_per_cm = min(px_per_cm, (h - 70) / ruler_cm)  # 눈금자 전체가 화면에 들어오게

    def cond_at(t: float) -> str:
        c = conditions[0][1]
        for ts, name in conditions:
            if t >= ts:
                c = name
        return c

    bottom_y = h - 40                      # 0cm 위치(물통 바닥)
    cx0, cx1 = w // 2 - 120, w // 2 + 120  # 물통 좌우
    ruler_x = cx0 + 20

    writer = cv2.VideoWriter(str(session.video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = int(round(duration * fps)) + 1
    for i in range(n):
        t = i / fps
        level = float(np.interp(t, pt, py))
        cond = cond_at(t)
        img = np.full((h, w, 3), 200, np.uint8)
        # 물통
        cv2.rectangle(img, (cx0, bottom_y - int(ruler_cm * px_per_cm) - 10), (cx1, bottom_y), (90, 90, 90), 3)
        # 물
        water_y = int(round(bottom_y - level * px_per_cm))
        cv2.rectangle(img, (cx0 + 2, water_y), (cx1 - 2, bottom_y - 2), (180, 120, 60), -1)
        # 눈금자 (물 위에 그려 보이게)
        cv2.rectangle(img, (ruler_x, bottom_y - int(ruler_cm * px_per_cm)), (ruler_x + 40, bottom_y), (230, 230, 230), -1)
        for cm in range(ruler_cm + 1):
            y = int(round(bottom_y - cm * px_per_cm))
            ln = 20 if cm % 5 == 0 else 10
            cv2.line(img, (ruler_x, y), (ruler_x + ln, y), (0, 0, 0), 1)
            if cm % 5 == 0:
                cv2.putText(img, str(cm), (ruler_x + 22, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
        # 수면선 (자 위로 비침)
        cv2.line(img, (cx0 + 2, water_y), (cx1 - 2, water_y), (120, 70, 30), 2)

        if cond == "dim":
            img = (img.astype(np.float32) * 0.35).astype(np.uint8)
        elif cond == "reflection":
            overlay = img.copy()
            for _ in range(4):
                x = int(rng.integers(cx0, cx1 - 60))
                y = int(rng.integers(max(water_y - 5, 0), min(water_y + 40, bottom_y)))
                cv2.ellipse(overlay, (x, y), (int(rng.integers(20, 60)), 4), 0, 0, 360, (255, 255, 255), -1)
            img = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)
        noise = rng.normal(0, 4, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        writer.write(img)
    writer.release()

    labels = []
    t = 0.0
    while t <= duration + 1e-9:
        labels.append(Label(round(t, 3), round(float(np.interp(t, pt, py)), 3), cond_at(t), "synthetic"))
        t += label_every_sec
    session.save_labels(labels)
    session.save_meta(SessionMeta(
        session_id=session.path.name,
        camera="synthetic",
        source="synthetic",
        fps=fps,
        width=w,
        height=h,
        container="합성 물통",
        ruler=f"{ruler_cm}cm 자, 0cm = 물통 바닥, {px_per_cm}px/cm",
        ruler_zero_note="물통 바닥",
        conditions=[],
        alarm_threshold_cm=alarm_threshold_cm,
        notes="도구 점검용 합성 데이터",
    ))
    return session
