"""명령줄 도구.

    python -m damlevel record   data/s01 --source 0 --camera "노트북 웹캠" --conditions indoor_light
    python -m damlevel import   phone.mp4 data/s02 --camera "갤럭시 후면"
    python -m damlevel label    data/s01
    python -m damlevel check    data
    python -m damlevel synth    data/synth01
    python -m damlevel evaluate data --methods oracle noisy_oracle --threshold 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .dataset import KNOWN_CONDITIONS, Session, SessionMeta, list_sessions


def _meta_from_args(args, session_dir: str) -> SessionMeta:
    return SessionMeta(
        session_id=Path(session_dir).name,
        camera=args.camera or "",
        container=args.container or "",
        ruler=args.ruler or "",
        ruler_zero_note=args.ruler_zero or "",
        camera_distance_cm=args.distance,
        camera_angle_deg=args.angle,
        conditions=args.conditions or [],
        alarm_threshold_cm=args.threshold,
        notes=args.notes or "",
    )


def _add_meta_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("촬영 정보 (meta.json에 저장)")
    g.add_argument("--camera", help="카메라 이름, 예: '노트북 웹캠', '갤럭시 S23 후면'")
    g.add_argument("--container", help="물통 설명, 예: '투명 페트병 2L'")
    g.add_argument("--ruler", help="눈금자 설명, 예: '30cm 쇠자'")
    g.add_argument("--ruler-zero", help="0cm 기준 위치, 예: '물통 바닥'")
    g.add_argument("--distance", type=float, help="카메라~눈금자 거리(cm)")
    g.add_argument("--angle", type=float, help="카메라가 내려다보는 각도(도, 0=수평)")
    g.add_argument("--conditions", nargs="*", help=f"조건 태그: {' '.join(KNOWN_CONDITIONS)}")
    g.add_argument("--threshold", type=float, help="이 세션의 알람 기준 수위(cm)")
    g.add_argument("--notes", help="메모")


def cmd_record(args) -> int:
    from .record import record

    record(args.session, source=args.source, width=args.width, height=args.height,
           meta=_meta_from_args(args, args.session), show=not args.no_preview, max_seconds=args.max_seconds)
    return 0


def cmd_import(args) -> int:
    from .record import import_video

    import_video(args.video, args.session, meta=_meta_from_args(args, args.session))
    return 0


def cmd_label(args) -> int:
    from .label import run_label_gui

    run_label_gui(args.session)
    return 0


def cmd_synth(args) -> int:
    from .synth import make_synthetic_session

    s = make_synthetic_session(args.session, duration=args.duration, fps=args.fps, seed=args.seed,
                               alarm_threshold_cm=args.threshold)
    print(f"합성 세션 생성: {s.path}")
    return 0


def check_session(s: Session) -> list[str]:
    """세션 폴더에 문제가 없는지 본다. 문제 목록을 돌려준다 (빈 목록 = 정상)."""
    from .video import video_info

    problems = []
    if not s.video_path.exists():
        problems.append("video.mp4 없음")
    try:
        meta = s.load_meta()
    except Exception as e:  # noqa: BLE001
        return problems + [f"meta.json 읽기 실패: {e}"]
    labels = s.load_labels()
    if len(labels) < 2:
        problems.append(f"정답 라벨이 {len(labels)}개뿐 (최소 2개, 권장: 수위가 바뀔 때마다)")
    if s.video_path.exists():
        info = video_info(s.video_path)
        times = s.load_frame_times()
        dur = float(times[-1]) if times is not None and len(times) else info["frames"] / (info["fps"] or 30)
        if labels and (labels[0].t_sec > dur or labels[-1].t_sec > dur + 1):
            problems.append(f"라벨 시각이 영상 길이({dur:.1f}s)를 넘음")
        if labels:
            covered = labels[-1].t_sec - labels[0].t_sec
            if dur > 0 and covered / dur < 0.5:
                problems.append(f"정답이 영상의 {covered / dur:.0%}만 덮음 (처음·끝에도 라벨을 넣으세요)")
    for a, b in zip(labels, labels[1:]):
        if b.t_sec - a.t_sec > 30 and abs(b.level_cm - a.level_cm) > 2:
            problems.append(f"{a.t_sec:.0f}s~{b.t_sec:.0f}s 사이 라벨 간격이 넓고 수위가 {abs(b.level_cm - a.level_cm):g}cm 변함 "
                            "(중간 라벨 권장)")
    if not meta.conditions and not any(l.condition for l in labels):
        problems.append("조건 태그가 없음 (조명/반사 조건별 비교가 안 됨)")
    return problems


def cmd_check(args) -> int:
    sessions = list_sessions(args.root)
    if not sessions:
        print(f"세션이 없습니다: {args.root}")
        return 1
    bad = 0
    for s in sessions:
        problems = check_session(s)
        labels = s.load_labels()
        conds = sorted({l.condition for l in labels if l.condition} | set(s.load_meta().conditions))
        status = "OK " if not problems else "!! "
        print(f"{status}{s.path.name}: 라벨 {len(labels)}개, 조건 {', '.join(conds) or '-'}")
        for p in problems:
            print(f"     - {p}")
        bad += bool(problems)
    return 1 if bad else 0


def _parse_method_args(items: list[str] | None) -> dict[str, dict]:
    """'noisy_oracle.noise_cm=3' 꼴을 {'noisy_oracle': {'noise_cm': 3.0}}로."""
    out: dict[str, dict] = {}
    for it in items or []:
        key, _, v = it.partition("=")
        name, _, k = key.partition(".")
        if not k or not v:
            raise SystemExit(f"--method-arg 형식 오류: {it} (예: noisy_oracle.noise_cm=3)")
        try:
            val: object = float(v)
        except ValueError:
            val = v
        out.setdefault(name, {})[k] = val
    return out


def cmd_evaluate(args) -> int:
    from .evaluate import evaluate, format_table
    from .methods import get_method

    sessions = [s for s in list_sessions(args.root) if s.load_labels()]
    if not sessions:
        print(f"정답 라벨이 있는 세션이 없습니다: {args.root}")
        return 1
    margs = _parse_method_args(args.method_arg)
    methods = [get_method(m, **margs.get(m, {})) for m in args.methods]
    reports = evaluate(methods, sessions, args.out, tol_cm=args.tol, threshold_cm=args.threshold,
                       confirm_frames=args.confirm_frames, max_alarm_delay_sec=args.max_delay, stride=args.stride)
    print(format_table(reports))
    print(f"\n자세한 결과: {args.out}/summary.csv, {args.out}/<방법>/<세션>/predictions.csv")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m damlevel", description="댐 수위 인식 테스트 데이터 도구")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("record", help="웹캠/휴대폰(IP 카메라)으로 녹화하며 정답 수위 입력")
    p.add_argument("session", help="세션 폴더, 예: data/s01_daylight")
    p.add_argument("--source", default="0", help="웹캠 번호(0,1,..) 또는 영상 주소(http://...)")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--max-seconds", type=float)
    _add_meta_args(p)
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("import", help="휴대폰 카메라 앱으로 찍은 영상 가져오기")
    p.add_argument("video")
    p.add_argument("session")
    _add_meta_args(p)
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("label", help="영상을 보며 정답 수위 라벨 달기/고치기")
    p.add_argument("session")
    p.set_defaults(func=cmd_label)

    p = sub.add_parser("check", help="세션 폴더 점검")
    p.add_argument("root", help="세션 폴더 하나 또는 여러 세션이 든 폴더")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("synth", help="도구 점검용 합성 세션 만들기")
    p.add_argument("session")
    p.add_argument("--duration", type=float, default=20.0)
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threshold", type=float, default=20.0)
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("evaluate", help="인식 방법들의 오차·지연 평가")
    p.add_argument("root", help="세션 폴더 하나 또는 여러 세션이 든 폴더")
    p.add_argument("--methods", nargs="+", default=["oracle"])
    p.add_argument("--method-arg", nargs="*", help="방법별 인자, 예: noisy_oracle.noise_cm=3 noisy_oracle.lag_sec=2")
    p.add_argument("--out", default="results/latest")
    p.add_argument("--tol", type=float, default=5.0, help="허용 오차 cm (기본 5)")
    p.add_argument("--threshold", type=float, help="알람 기준 cm (없으면 각 세션 meta의 값)")
    p.add_argument("--confirm-frames", type=int, default=1, help="알람 확정에 필요한 연속 프레임 수")
    p.add_argument("--max-delay", type=float, default=10.0, help="허용 알람 지연 초 (기본 10)")
    p.add_argument("--stride", type=int, default=1, help="N 프레임마다 1장만 처리")
    p.set_defaults(func=cmd_evaluate)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
