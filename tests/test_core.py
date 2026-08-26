import pytest

from quantum_agent.core import (
    Feature,
    decode_repetition_code,
    features_to_qubit_bits,
    validate_features,
)


def test_validate_features_requires_exactly_10_bounded_features():
    features = [Feature(name=f"f{i}", value=i / 10, description="") for i in range(10)]
    assert validate_features(features) == features


def test_validate_features_rejects_wrong_count_and_out_of_range():
    with pytest.raises(ValueError, match="10"):
        validate_features([Feature(name="only-one", value=0.5, description="")])
    with pytest.raises(ValueError, match="0.0 and 1.0"):
        validate_features([Feature(name=f"f{i}", value=1.2 if i == 0 else 0.5, description="") for i in range(10)])


def test_features_are_encoded_into_stable_binary_payload():
    features = [Feature(name=f"f{i}", value=0.0 if i == 0 else 1.0, description="") for i in range(10)]
    bits = features_to_qubit_bits(features)
    assert len(bits) == 10
    assert bits[0] == 0 and all(bit == 1 for bit in bits[1:])


def test_repetition_code_majority_vote_corrects_single_bit_flip():
    assert decode_repetition_code([0, 1, 0]) == 0
    assert decode_repetition_code([1, 1, 0]) == 1
    with pytest.raises(ValueError):
        decode_repetition_code([0, 1])
