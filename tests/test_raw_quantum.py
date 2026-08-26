from quantum_agent.core import FEATURE_NAMES, Feature
from quantum_agent.quantum import build_feature_circuits, normalize_measurement_counts, validate_timeout


def five_features():
    return [Feature(name=name, value=i / 5, description="") for i, name in enumerate(FEATURE_NAMES)]


def test_builds_five_one_qubit_feature_preserving_circuits_without_qec():
    circuits = build_feature_circuits(five_features())
    assert len(circuits) == 5
    assert all(c.num_qubits == 1 and c.num_clbits == 1 for c in circuits)
    assert all("measure" in c.count_ops() and "cx" not in c.count_ops() for c in circuits)


def test_normalize_counts_preserves_raw_counts():
    assert normalize_measurement_counts({"0": 3, "1": 1}) == {"0": 3, "1": 1}


def test_timeout_is_strictly_eleven_seconds():
    validate_timeout(11.0)
    try:
        validate_timeout(11.01)
    except ValueError:
        pass
    else:
        raise AssertionError("timeout > 11 should fail")
