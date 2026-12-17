"""수위 인식 방법들.

새 방법을 넣으려면 `base.Method`를 상속해 `process()`를 구현하고
아래 `REGISTRY`에 이름을 등록한다. 모든 방법은 같은 평가 도구로 비교된다.
"""

from __future__ import annotations

from .base import Method
from .oracle import NoisyOracle, Oracle

REGISTRY: dict[str, type[Method]] = {
    "oracle": Oracle,
    "noisy_oracle": NoisyOracle,
}


def get_method(name: str, **kwargs) -> Method:
    if name not in REGISTRY:
        raise KeyError(f"모르는 방법: {name}. 가능한 것: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[name](**kwargs)


__all__ = ["Method", "REGISTRY", "get_method"]
