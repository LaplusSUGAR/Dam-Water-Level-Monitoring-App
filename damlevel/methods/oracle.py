"""평가 도구 점검용 기준 방법.

- oracle: 정답을 그대로 돌려준다. 오차 0, 지연 ~0이 나와야 평가 도구가 맞게 도는 것.
- noisy_oracle: 정답에 잡음·지연을 섞는다. 지표가 잡음 크기에 맞게 변하는지 확인용.
이 둘은 실제 인식 방법이 아니다.
"""

from __future__ import annotations

import numpy as np

from ..dataset import GroundTruth, Session, SessionMeta
from .base import Method


class Oracle(Method):
    name = "oracle"

    def reset(self, session: Session, meta: SessionMeta) -> None:
        self.gt = GroundTruth(session.load_labels())

    def process(self, frame: np.ndarray, t_sec: float) -> float | None:
        return self.gt.level_at(t_sec)


class NoisyOracle(Oracle):
    name = "noisy_oracle"

    def __init__(self, noise_cm: float = 2.0, lag_sec: float = 0.0, drop_rate: float = 0.0, seed: int = 0):
        self.noise_cm = float(noise_cm)
        self.lag_sec = float(lag_sec)
        self.drop_rate = float(drop_rate)
        self.seed = int(seed)

    def reset(self, session: Session, meta: SessionMeta) -> None:
        super().reset(session, meta)
        self.rng = np.random.default_rng(self.seed)

    def process(self, frame: np.ndarray, t_sec: float) -> float | None:
        if self.rng.random() < self.drop_rate:
            return None
        t = max(t_sec - self.lag_sec, self.gt.t_start)
        v = self.gt.level_at(t)
        if v is None:
            return None
        return v + float(self.rng.normal(0.0, self.noise_cm))
