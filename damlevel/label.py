"""정답 수위 라벨링 도구.

영상을 한 프레임씩 넘겨 보면서 눈금자를 읽고, 그 시각의 실제 수위(cm)를 기록한다.
마우스를 올린 곳은 오른쪽 위에 확대해서 보여 준다 (눈금 읽기용).

키:
    space        재생 / 일시정지
    d / a        다음 / 이전 프레임
    l / j        1초 앞 / 뒤
    L / J        10초 앞 / 뒤
    n / p        다음 / 이전 라벨로 이동
    e            지금 시각에 수위 입력 (터미널에서 입력)
    c            이후 라벨의 조건 태그 바꾸기 (터미널에서 입력)
    x            지금 시각에서 가장 가까운 라벨 지우기 (0.5초 이내)
    s            저장
    q / ESC      저장하고 끝내기
"""

from __future__ import annotations

import cv2
import numpy as np

from .dataset import KNOWN_CONDITIONS, GroundTruth, Label, Session


class LabelEditor:
    """GUI와 분리된 라벨 편집 로직 (테스트 가능하게)."""

    def __init__(self, labels: list[Label] | None = None):
        self.labels: list[Label] = sorted(labels or [], key=lambda l: l.t_sec)
        self.dirty = False

    def add(self, t_sec: float, level_cm: float, condition: str = "", note: str = "") -> Label:
        # 같은 시각(10ms 이내)에 이미 라벨이 있으면 덮어쓴다
        self.labels = [l for l in self.labels if abs(l.t_sec - t_sec) > 0.01]
        label = Label(round(t_sec, 3), level_cm, condition, note)
        self.labels.append(label)
        self.labels.sort(key=lambda l: l.t_sec)
        self.dirty = True
        return label

    def nearest(self, t_sec: float, max_dt: float = 0.5) -> Label | None:
        if not self.labels:
            return None
        best = min(self.labels, key=lambda l: abs(l.t_sec - t_sec))
        return best if abs(best.t_sec - t_sec) <= max_dt else None

    def delete_near(self, t_sec: float, max_dt: float = 0.5) -> Label | None:
        target = self.nearest(t_sec, max_dt)
        if target is not None:
            self.labels.remove(target)
            self.dirty = True
        return target

    def next_after(self, t_sec: float) -> Label | None:
        for l in self.labels:
            if l.t_sec > t_sec + 1e-6:
                return l
        return None

    def prev_before(self, t_sec: float) -> Label | None:
        for l in reversed(self.labels):
            if l.t_sec < t_sec - 1e-6:
                return l
        return None

    def interpolated(self, t_sec: float) -> float | None:
        if not self.labels:
            return None
        return GroundTruth(self.labels).level_at(t_sec)


class _Player:
    """프레임 단위 이동이 되는 간단한 영상 플레이어."""

    def __init__(self, session: Session):
        self.cap = cv2.VideoCapture(str(session.video_path))
        if not self.cap.isOpened():
            raise FileNotFoundError(session.video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        times = session.load_frame_times()
        if times is None or len(times) == 0:
            times = np.arange(max(self.n, 1)) / self.fps
        self.times = times
        self.n = min(self.n, len(times)) if self.n > 0 else len(times)
        self.idx = -1
        self.frame = None
        self.goto(0)

    def time_of(self, idx: int) -> float:
        return float(self.times[min(idx, len(self.times) - 1)])

    def index_at(self, t: float) -> int:
        return int(np.clip(np.searchsorted(self.times, t), 0, self.n - 1))

    def goto(self, idx: int) -> None:
        idx = int(np.clip(idx, 0, self.n - 1))
        if idx == self.idx and self.frame is not None:
            return
        if idx != self.idx + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.cap.read()
        if ok:
            self.frame = frame
            self.idx = idx

    def release(self) -> None:
        self.cap.release()


def _prompt(text: str) -> str:
    try:
        return input(text)
    except EOFError:
        return ""


def run_label_gui(session_dir, max_display_width: int = 1280) -> None:
    session = Session(session_dir)
    editor = LabelEditor(session.load_labels())
    meta = session.load_meta()
    condition = editor.labels[-1].condition if editor.labels and editor.labels[-1].condition else (
        meta.conditions[0] if meta.conditions else "")
    player = _Player(session)
    mouse = {"x": -1, "y": -1}
    win = "label (q: save & quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, flags, param):
        mouse["x"], mouse["y"] = x, y

    cv2.setMouseCallback(win, on_mouse)
    playing = False
    print(__doc__)
    print(f"조건 태그 예: {', '.join(KNOWN_CONDITIONS)}")

    def save():
        session.save_labels(editor.labels)
        editor.dirty = False
        print(f"저장: {session.labels_path} (라벨 {len(editor.labels)}개)")

    while True:
        frame = player.frame
        h, w = frame.shape[:2]
        scale = min(1.0, max_display_width / w)
        disp = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame.copy()
        dh, dw = disp.shape[:2]
        t = player.time_of(player.idx)

        # 확대창: 원본 해상도에서 잘라 3배 확대
        if 0 <= mouse["x"] < dw and 0 <= mouse["y"] < dh:
            cx, cy = int(mouse["x"] / scale), int(mouse["y"] / scale)
            r = 60
            x0, y0 = max(cx - r, 0), max(cy - r, 0)
            crop = frame[y0:min(cy + r, h), x0:min(cx + r, w)]
            if crop.size:
                zoom = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
                zh, zw = zoom.shape[:2]
                zh, zw = min(zh, dh), min(zw, dw)
                disp[0:zh, dw - zw:dw] = zoom[:zh, :zw]
                cv2.line(disp, (dw - zw, zh // 2), (dw, zh // 2), (0, 255, 255), 1)
                cv2.rectangle(disp, (dw - zw, 0), (dw - 1, zh - 1), (0, 255, 255), 1)

        interp = editor.interpolated(t)
        near = editor.nearest(t, 0.5 / player.fps + 1e-3)
        info = f"t={t:7.2f}s  frame {player.idx}/{player.n - 1}  cond={condition or '-'}"
        info2 = f"label here: {near.level_cm:g}cm" if near else (
            f"interp: {interp:.1f}cm" if interp is not None else "no label")
        for i, txt in enumerate([info, info2 + f"   labels={len(editor.labels)}" + ("  *unsaved" if editor.dirty else "")]):
            cv2.putText(disp, txt, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(disp, txt, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        # 타임라인
        t_total = max(player.time_of(player.n - 1), 1e-6)
        bar_y = dh - 12
        cv2.rectangle(disp, (0, bar_y - 6), (dw, dh), (40, 40, 40), -1)
        for l in editor.labels:
            x = int(l.t_sec / t_total * (dw - 1))
            cv2.line(disp, (x, bar_y - 6), (x, dh), (0, 200, 255), 1)
        x = int(t / t_total * (dw - 1))
        cv2.line(disp, (x, bar_y - 10), (x, dh), (255, 255, 255), 2)

        cv2.imshow(win, disp)
        key = cv2.waitKey(int(1000 / player.fps) if playing else 30)
        if key == -1:
            if playing:
                if player.idx >= player.n - 1:
                    playing = False
                else:
                    player.goto(player.idx + 1)
            continue
        ch = chr(key & 0xFF) if (key & 0xFF) < 128 else ""
        if ch == " ":
            playing = not playing
        elif ch == "d":
            player.goto(player.idx + 1)
        elif ch == "a":
            player.goto(player.idx - 1)
        elif ch == "l":
            player.goto(player.index_at(t + 1))
        elif ch == "j":
            player.goto(player.index_at(t - 1))
        elif ch == "L":
            player.goto(player.index_at(t + 10))
        elif ch == "J":
            player.goto(player.index_at(t - 10))
        elif ch == "n":
            l = editor.next_after(t)
            if l:
                player.goto(player.index_at(l.t_sec))
        elif ch == "p":
            l = editor.prev_before(t)
            if l:
                player.goto(player.index_at(l.t_sec))
        elif ch == "e":
            playing = False
            raw = _prompt(f"[{t:.2f}s] 수위(cm) [메모]: ").strip()
            if raw:
                parts = raw.split(maxsplit=1)
                try:
                    lv = float(parts[0])
                    editor.add(t, lv, condition, parts[1] if len(parts) > 1 else "")
                    print(f"  추가: {t:.2f}s = {lv:g}cm ({condition or '-'})")
                except ValueError:
                    print("  숫자가 아닙니다. 취소.")
        elif ch == "c":
            playing = False
            condition = _prompt(f"조건 태그 ({', '.join(KNOWN_CONDITIONS)}): ").strip()
            print(f"  이후 라벨 조건: {condition or '(없음)'}")
        elif ch == "x":
            removed = editor.delete_near(t)
            print(f"  삭제: {removed.t_sec:.2f}s {removed.level_cm:g}cm" if removed else "  가까운 라벨 없음")
        elif ch == "s":
            save()
        elif ch == "q" or key == 27:
            if editor.dirty:
                save()
            break

    player.release()
    cv2.destroyAllWindows()
