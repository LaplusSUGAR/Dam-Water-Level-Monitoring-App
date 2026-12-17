# 데이터셋 형식

세션 = 한 번의 촬영. 폴더 하나에 아래 파일이 들어갑니다.

```
data/s01_indoor_slowfill/
├── video.mp4     원본 영상 (글자·표시 없음)
├── meta.json     촬영 조건
├── frames.csv    (있으면) 프레임별 실제 시각
└── labels.csv    정답 수위
```

## meta.json

```json
{
  "session_id": "s01_indoor_slowfill",
  "camera": "노트북 웹캠",
  "source": "camera:0",           // camera:<번호|주소>, phone_import, synthetic
  "fps": 29.7, "width": 1280, "height": 720,
  "container": "투명 수납함",
  "ruler": "30cm 쇠자",
  "ruler_zero_note": "통 바닥",
  "camera_distance_cm": 40,
  "camera_angle_deg": 0,
  "conditions": ["indoor_light"],  // 세션 기본 조건 태그
  "alarm_threshold_cm": 15,        // 이 세션의 알람 기준값 (없으면 null)
  "recorded_at": "2026-12-17T21:00:00",
  "notes": ""
}
```

## frames.csv

`frame,t_sec` — 프레임 번호와 녹화 시작 후 초. 웹캠·휴대폰은 fps가 일정하지 않아서 실제 시각을 따로 저장합니다.
없으면 `프레임 번호 / fps`로 계산합니다.

## labels.csv

| 열 | 뜻 |
|---|---|
| `t_sec` | 영상 시각(초) |
| `level_cm` | 그 시각의 실제 수위(cm, 눈금자 0 기준) |
| `condition` | (선택) 이 시각부터의 조건 태그. 비우면 이전 라벨 또는 meta의 조건을 씀 |
| `note` | (선택) 메모 |

- 라벨 사이는 **선형 보간**합니다. 첫 라벨 전, 마지막 라벨 후는 평가하지 않습니다.
- 조건 태그 목록: `daylight`, `indoor_light`, `dim`, `backlight`, `reflection`, `glare`, `turbid`, `ripple`, `night_ir`.

## 평가 결과 (`results/<이름>/`)

- `summary.csv` / `summary.json`: 방법 × 세션별 지표
- `<방법>/<세션>/predictions.csv`: 프레임별 정답, 예측, 오차, 처리 시간(ms), 조건
- `<방법>/<세션>/report.json`: 조건별 오차, 알람 결과 포함 전체 보고

알람 판정 (`alarm_status`):

| 값 | 뜻 |
|---|---|
| `ok` | 정답이 기준을 넘은 뒤 허용 시간(기본 10초) 안에 울림 |
| `late` | 울렸지만 허용 시간보다 늦음 |
| `early` | 정답보다 먼저 울림 (오차 때문에) |
| `missed` | 정답은 넘었는데 안 울림 |
| `false_alarm` | 정답은 안 넘었는데 울림 |
| `no_event` | 둘 다 안 넘음 |

`passed`는 "오차 95백분위 ≤ 허용오차(기본 5cm) 이고 알람이 missed/late/false_alarm이 아님"일 때 PASS입니다.

## 새 인식 방법 추가하기

`damlevel/methods/`에 `Method`를 상속한 클래스를 만들고 `REGISTRY`에 등록합니다.

```python
class MyMethod(Method):
    name = "my_method"
    def reset(self, session, meta): ...          # 세션마다 한 번
    def process(self, frame, t_sec) -> float | None:  # 프레임마다, cm 또는 None
        ...
```

`labels.csv`(정답)는 읽으면 안 됩니다. 그러면 `python -m damlevel evaluate data --methods my_method oracle` 로 비교됩니다.
