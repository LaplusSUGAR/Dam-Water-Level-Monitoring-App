"""영상 읽기 도우미: 프레임과 그 프레임의 촬영 시각(초)을 함께 준다."""

from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np

from .dataset import Session


def open_video(path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"영상을 열 수 없습니다: {path}")
    return cap


def iter_frames(session: Session, stride: int = 1) -> Iterator[tuple[int, float, np.ndarray]]:
    """(프레임 번호, 시각 초, BGR 이미지)를 차례로 준다.

    frames.csv가 있으면 그 시각을 쓰고(웹캠은 fps가 들쭉날쭉하므로),
    없으면 프레임 번호 / fps로 계산한다.
    """
    cap = open_video(session.video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    times = session.load_frame_times()
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                if times is not None and idx < len(times):
                    t = float(times[idx])
                else:
                    t = idx / fps
                yield idx, t, frame
            idx += 1
    finally:
        cap.release()


def video_info(path) -> dict:
    cap = open_video(path)
    try:
        return {
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        cap.release()
