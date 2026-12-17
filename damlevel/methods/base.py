"""모든 수위 인식 방법이 따르는 공통 인터페이스."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..dataset import Session, SessionMeta


class Method(ABC):
    """프레임 하나를 받아 수위(cm)를 돌려주는 인식기.

    - `reset()`은 세션마다 한 번 불린다. 세션 정보(카메라, 눈금자 설명 등)를 받아 준비한다.
    - `process()`는 프레임마다 불린다. 이 호출에 걸린 시간이 처리 지연으로 측정된다.
      수위를 못 읽었으면 None을 돌려준다 (평가에서 '측정 실패'로 집계).
    - 정답 라벨(labels.csv)을 읽으면 안 된다. 예외는 성능 상한 확인용 oracle뿐이다.
    """

    name: str = "base"

    def reset(self, session: Session, meta: SessionMeta) -> None:  # noqa: B027
        pass

    @abstractmethod
    def process(self, frame: np.ndarray, t_sec: float) -> float | None:
        raise NotImplementedError
