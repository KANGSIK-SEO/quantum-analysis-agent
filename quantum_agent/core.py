from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

FEATURE_NAMES = (
    "composition_balance",
    "colorfulness",
    "brightness",
    "contrast",
    "texture",
)


@dataclass(frozen=True)
class Feature:
    name: str
    value: float
    description: str = ""


def validate_features(features: Iterable[Feature]) -> list[Feature]:
    items = list(features)
    if len(items) != 5:
        raise ValueError("이미지 feature는 정확히 5개여야 합니다.")
    if tuple(f.name for f in items) != FEATURE_NAMES:
        raise ValueError(f"feature 이름/순서는 다음과 같아야 합니다: {', '.join(FEATURE_NAMES)}")
    if any(not 0.0 <= f.value <= 1.0 for f in items):
        raise ValueError("각 feature value는 0.0과 1.0 사이여야 합니다.")
    return items
