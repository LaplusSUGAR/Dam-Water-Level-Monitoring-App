"""웹캠/휴대폰(IP 카메라) 녹화와 휴대폰 영상 가져오기.

녹화 중에 터미널에 숫자를 치고 Enter를 누르면 그 순간의 정답 수위(cm)로 기록된다.
나중에 label 도구로 영상을 보며 고치거나 더 채울 수 있다.
"""

from __future__ import annotations

import datetime as _dt
import queue
import shutil
import sys
import threading
import time
from pathlib import Path

import cv2

from .dataset import KNOWN_CONDITIONS, Label, Session, SessionMeta


def _parse_source(source: str):
    """'0' 같은 숫자는 웹캠 번호, 나머지는 URL/파일 경로로 본다."""
    return int(source) if source.isdigit() else source


def _stdin_reader(q: "queue.Queue[tuple[float, str]]", t0_holder: list[float], stop: threading.Event):
    while not stop.is_set():
        try:
            line = sys.stdin.readline()
        except Exception:
            return
        if not line:
            return
        if t0_holder:
            q.put((time.perf_counter() - t0_holder[0], line.strip()))


def parse_live_entry(text: str, current_condition: str) -> tuple[Label | None, str, str]:
    """터미널 입력 한 줄을 해석한다.

    - "12.5"            -> 수위 12.5cm 라벨
    - "12.5 물 붓는 중"  -> 수위 + 메모
    - "c reflection"    -> 이후 조건을 reflection으로 바꿈
    반환: (라벨 또는 None, 새 condition, 사용자에게 보여줄 메시지)
    """
    text = text.strip()
    if not text:
        return None, current_condition, ""
    parts = text.split(maxsplit=1)
    if parts[0].lower() == "c":
        new_cond = parts[1].strip() if len(parts) > 1 else ""
        msg = f"조건 변경: {new_cond or '(없음)'}"
        if new_cond and new_cond not in KNOWN_CONDITIONS:
            msg += "  (참고: 기본 목록에 없는 태그)"
        return None, new_cond, msg
    try:
        level = float(parts[0])
    except ValueError:
        return None, current_condition, f"무시함: '{text}' (숫자 cm 또는 'c 조건' 형식으로 입력)"
    note = parts[1] if len(parts) > 1 else ""
    return Label(0.0, level, current_condition, note), current_condition, f"기록: {level:g} cm"


def record(
    session_dir: str | Path,
    source: str = "0",
    width: int | None = None,
    height: int | None = None,
    fps_hint: float = 30.0,
    meta: SessionMeta | None = None,
    show: bool = True,
    max_seconds: float | None = None,
) -> Session:
    session = Session(session_dir)
    if session.video_path.exists():
        raise FileExistsError(f"이미 영상이 있습니다: {session.video_path} (다른 세션 이름을 쓰세요)")
    session.path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(_parse_source(source))
    if not cap.isOpened():
        raise RuntimeError(f"카메라를 열 수 없습니다: {source}")
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("카메라에서 첫 프레임을 받지 못했습니다.")
    h, w = frame.shape[:2]
    cam_fps = cap.get(cv2.CAP_PROP_FPS) or fps_hint
    if cam_fps <= 1 or cam_fps > 240:
        cam_fps = fps_hint

    tmp_path = session.path / "video.tmp.mp4"
    writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), cam_fps, (w, h))

    meta = meta or SessionMeta(session_id=session.path.name)
    meta.session_id = meta.session_id or session.path.name
    meta.source = meta.source or f"camera:{source}"
    meta.width, meta.height = w, h
    meta.recorded_at = _dt.datetime.now().isoformat(timespec="seconds")
    condition = meta.conditions[0] if meta.conditions else ""

    labels: list[Label] = []
    times: list[float] = []
    entries: "queue.Queue[tuple[float, str]]" = queue.Queue()
    stop = threading.Event()
    t0_holder: list[float] = []
    threading.Thread(target=_stdin_reader, args=(entries, t0_holder, stop), daemon=True).start()

    print("녹화 시작. 터미널에 수위(cm)를 치고 Enter → 그 순간의 정답으로 기록됩니다.")
    print("  예) 12.5   |   12.5 물 붓는 중   |   c reflection (조건 바꾸기)")
    print("  영상 창에서 q 또는 ESC = 녹화 끝")

    t0 = time.perf_counter()
    t0_holder.append(t0)
    try:
        while True:
            t = time.perf_counter() - t0
            writer.write(frame)
            times.append(t)

            while not entries.empty():
                t_entry, text = entries.get()
                label, condition, msg = parse_live_entry(text, condition)
                if label is not None:
                    label.t_sec = t_entry
                    labels.append(label)
                    session.save_labels(labels)  # 중간에 꺼져도 남도록 매번 저장
                if msg:
                    print(f"  [{t_entry:7.2f}s] {msg}")

            if show:
                preview = frame.copy()  # 저장 영상에는 글자를 넣지 않는다
                last = f"{labels[-1].level_cm:g}cm" if labels else "-"
                cv2.putText(preview, f"REC {t:6.1f}s  last={last}  cond={condition or '-'}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow("record (q: stop)", preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            if max_seconds is not None and t >= max_seconds:
                break
            ok, frame = cap.read()
            if not ok:
                print("카메라 프레임이 끊겼습니다. 녹화를 끝냅니다.")
                break
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        cap.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()

    # 실제 평균 fps로 기록 (frames.csv가 정확한 시각을 따로 갖고 있음)
    if len(times) > 1:
        meta.fps = round((len(times) - 1) / (times[-1] - times[0]), 3)
    else:
        meta.fps = cam_fps
    shutil.move(str(tmp_path), session.video_path)
    session.save_frame_times(times)
    session.save_meta(meta)
    if labels:
        session.save_labels(labels)
    print(f"저장 완료: {session.path}  ({len(times)} 프레임, 라벨 {len(labels)}개, 평균 {meta.fps} fps)")
    return session


def import_video(video: str | Path, session_dir: str | Path, meta: SessionMeta | None = None) -> Session:
    """휴대폰 카메라 앱으로 찍은 영상을 세션 폴더로 가져온다.

    휴대폰 영상은 가변 프레임레이트인 경우가 많아, 프레임마다 영상 내 시각을 읽어
    frames.csv로 저장한다. mp4가 아니면 mp4로 다시 저장한다(소리는 버림).
    """
    video = Path(video)
    session = Session(session_dir)
    if session.video_path.exists():
        raise FileExistsError(f"이미 영상이 있습니다: {session.video_path}")
    session.path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"영상을 열 수 없습니다: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    reencode = video.suffix.lower() != ".mp4"
    writer = None
    times: list[float] = []
    w = h = 0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        t = pos_ms / 1000.0 if pos_ms and pos_ms > 0 else idx / fps
        if times and t <= times[-1]:
            t = times[-1] + 1.0 / fps
        times.append(t)
        h, w = frame.shape[:2]
        if reencode:
            if writer is None:
                writer = cv2.VideoWriter(str(session.video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
        idx += 1
    cap.release()
    if writer is not None:
        writer.release()
    if not times:
        raise RuntimeError(f"프레임을 읽지 못했습니다: {video}")
    if not reencode:
        shutil.copy2(video, session.video_path)
    # 첫 프레임을 0초로 맞춘다
    t_first = times[0]
    times = [t - t_first for t in times]

    meta = meta or SessionMeta(session_id=session.path.name)
    meta.session_id = meta.session_id or session.path.name
    meta.source = meta.source or "phone_import"
    meta.fps, meta.width, meta.height = round(fps, 3), w, h
    meta.notes = (meta.notes + "\n" if meta.notes else "") + f"원본 파일: {video.name}"
    session.save_frame_times(times)
    session.save_meta(meta)
    print(f"가져오기 완료: {session.path}  ({len(times)} 프레임, {times[-1]:.1f}초)")
    return session
