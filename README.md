# Dam-Water-Level-Monitoring-App

카메라로 댐 주변 수위를 측정하고, 기준 수위에 닿으면 비상 알람을 주는 시스템의 프로토타입입니다.
지금은 집에서 물통 + 눈금자 + 웹캠/휴대폰으로 테스트하는 PC용 Python 프로그램 단계입니다.

## 1단계: 테스트 데이터 도구 (`damlevel`)

여러 수위 인식 방법을 **같은 영상, 같은 정답**으로 비교하기 위한 도구입니다.

| 명령 | 하는 일 |
|---|---|
| `python -m damlevel record data/s01 --source 0` | 웹캠/IP 카메라 녹화 + 터미널로 정답 수위 입력 |
| `python -m damlevel import phone.mp4 data/s02` | 휴대폰으로 찍은 영상 가져오기 |
| `python -m damlevel label data/s02` | 영상을 보며 정답 수위 라벨 달기/고치기 |
| `python -m damlevel check data` | 세션 폴더 점검 |
| `python -m damlevel evaluate data --methods oracle` | 방법별 수위 오차·처리 시간·알람 지연 평가 |
| `python -m damlevel synth data/synth01` | 카메라 없이 도구를 시험할 합성 영상 |

- 촬영 가이드: [docs/stage1-home-filming-guide.md](docs/stage1-home-filming-guide.md)
- 데이터 형식·평가 지표: [docs/dataset-format.md](docs/dataset-format.md)

```bash
pip install -r requirements.txt
python -m pytest
```

임시 목표: 수위 오차 ±5cm, 기준 도달 후 알람 10초 이내 (`evaluate --tol 5 --max-delay 10`이 기본값).
