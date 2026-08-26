import pytest

from quantum_agent.core import FEATURE_NAMES, Feature, validate_features


def five_features():
    return [Feature(name=name, value=i / 5, description="") for i, name in enumerate(FEATURE_NAMES)]


def test_validate_features_requires_exactly_five_named_features():
    features = five_features()
    assert validate_features(features) == features
    with pytest.raises(ValueError, match="5개"):
        validate_features(features[:4])


def test_validate_features_rejects_out_of_range():
    features = five_features()
    bad = features[:1] + [Feature(features[1].name, 1.2)] + features[2:]
    with pytest.raises(ValueError, match="0.0과 1.0"):
        validate_features(bad)
