from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Feature:
    name: str
    value: float
    description: str = ""


def validate_features(features: Iterable[Feature]) -> list[Feature]:
    items = list(features)
    if len(items) != 10:
        raise ValueError("이미지 feature는 정확히 10개여야 합니다.")
    if any(not 0.0 <= f.value <= 1.0 for f in items):
        raise ValueError("각 feature value는 0.0 and 1.0 사이여야 합니다.")
    if any(not f.name.strip() for f in items):
        raise ValueError("모든 feature에는 이름이 필요합니다.")
    return items


def features_to_qubit_bits(features: Iterable[Feature]) -> list[int]:
    items = validate_features(features)
    return [1 if f.value >= 0.5 else 0 for f in items]


def decode_repetition_code(measured_bits: Iterable[int]) -> int:
    bits = list(measured_bits)
    if len(bits) != 3 or any(bit not in (0, 1) for bit in bits):
        raise ValueError("3개의 0/1 측정값이 필요합니다.")
    return int(sum(bits) >= 2)
