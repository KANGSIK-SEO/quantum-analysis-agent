from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .core import decode_repetition_code


@dataclass
class QuantumRunResult:
    backend: str
    shots: int
    counts: dict[str, int]
    logical_probability_1: float
    corrected_logical_bit: int
    note: str
    summary: "RepetitionSummary"


@dataclass(frozen=True)
class RepetitionSummary:
    normal_code: str
    normal_count: int
    error_patterns: list[tuple[str, int]]
    pre_correction_accuracy: float
    post_correction_accuracy: float
    detected_error_rate: float
    correction_success_rate: float


@dataclass(frozen=True)
class FeatureCorrectionSummary:
    feature_index: int
    input_bit: int
    counts: dict[str, int]
    corrected_bit: int
    pre_correction_accuracy: float
    post_correction_accuracy: float


def summarize_feature_counts(
    per_feature_counts: list[dict[str, int]], *, input_bits: list[int], shots: int
) -> list[FeatureCorrectionSummary]:
    """Decode each feature independently; never collapse features into one bit."""
    if len(per_feature_counts) != len(input_bits):
        raise ValueError("feature counts와 input_bits의 길이가 다릅니다.")
    summaries: list[FeatureCorrectionSummary] = []
    for index, (counts, input_bit) in enumerate(zip(per_feature_counts, input_bits)):
        if input_bit not in (0, 1):
            raise ValueError("input_bits는 0 또는 1이어야 합니다.")
        cleaned = {str(key).replace(" ", ""): int(value) for key, value in counts.items()}
        total = sum(cleaned.values()) or shots
        target = "111" if input_bit else "000"
        corrected_count = 0
        decoded_one_count = 0
        for code, count in cleaned.items():
            bits = [int(ch) for ch in code if ch in "01"]
            if len(bits) == 3:
                decoded_bit = decode_repetition_code(bits)
                decoded_one_count += decoded_bit * count
                if decoded_bit == input_bit:
                    corrected_count += count
        corrected_bit = int(decoded_one_count / total >= 0.5)
        summaries.append(
            FeatureCorrectionSummary(
                feature_index=index,
                input_bit=input_bit,
                counts=cleaned,
                corrected_bit=corrected_bit,
                pre_correction_accuracy=cleaned.get(target, 0) / total,
                post_correction_accuracy=corrected_count / total,
            )
        )
    return summaries


def summarize_repetition_counts(
    counts: dict[str, int], *, logical_bit: int, shots: int | None = None
) -> RepetitionSummary:
    """Turn raw 3-bit counts into honest pre/post majority-vote metrics."""
    if logical_bit not in (0, 1):
        raise ValueError("logical_bit must be 0 or 1")
    normal_code = "111" if logical_bit else "000"
    cleaned = {str(key).replace(" ", ""): int(value) for key, value in counts.items()}
    total = sum(cleaned.values()) or int(shots or 0)
    if total <= 0:
        raise ValueError("측정 counts가 비어 있습니다.")

    corrected_count = 0
    corrected_error_count = 0
    error_count = total - cleaned.get(normal_code, 0)
    errors: list[tuple[str, int]] = []
    for code, count in sorted(cleaned.items(), key=lambda item: (-item[1], item[0])):
        if code == normal_code:
            continue
        errors.append((code, count))
        bits = [int(ch) for ch in code if ch in "01"]
        if len(bits) == 3 and decode_repetition_code(bits) == logical_bit:
            corrected_count += count
            corrected_error_count += count

    normal_count = cleaned.get(normal_code, 0)
    corrected_count += normal_count
    return RepetitionSummary(
        normal_code=normal_code,
        normal_count=normal_count,
        error_patterns=errors,
        pre_correction_accuracy=normal_count / total,
        post_correction_accuracy=corrected_count / total,
        detected_error_rate=error_count / total,
        correction_success_rate=(corrected_error_count / error_count) if error_count else 1.0,
    )


def build_repetition_circuit(logical_bit: int):
    """3-qubit repetition-code circuit; majority vote corrects one bit flip."""
    from qiskit import QuantumCircuit

    if logical_bit not in (0, 1):
        raise ValueError("logical_bit must be 0 or 1")
    circuit = QuantumCircuit(3, 3)
    if logical_bit:
        circuit.x(0)
        circuit.x(1)
        circuit.x(2)
    circuit.barrier()
    circuit.measure([0, 1, 2], [0, 1, 2])
    return circuit


def _counts_from_pub_result(pub_result) -> dict[str, int]:
    """Read SamplerV2's named classical register without depending on bit order."""
    data = pub_result.data
    meas = getattr(data, "c", None) or getattr(data, "meas", None)
    if meas is None:
        raise RuntimeError("IBM Sampler 결과에서 측정 레지스터를 찾지 못했습니다.")
    counts = meas.get_counts()
    return {str(key): int(value) for key, value in counts.items()}


def _counts_from_sampler_result(result) -> dict[str, int]:
    return _counts_from_pub_result(result[0])


def run_feature_repetition_codes_on_ibm(
    *, token: str, crn: str, input_bits: list[int], backend_name: str | None = None, shots: int = 256
) -> list[FeatureCorrectionSummary]:
    """Run one 3-qubit repetition-code circuit per feature in one IBM job."""
    from qiskit import transpile
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

    service = QiskitRuntimeService(channel="ibm_cloud", token=token, instance=crn)
    backend = service.backend(backend_name) if backend_name else service.least_busy(operational=True, simulator=False)
    circuits = [transpile(build_repetition_circuit(bit), backend) for bit in input_bits]
    sampler = Sampler(mode=backend)
    result = sampler.run(circuits, shots=shots).result()
    per_feature_counts = [_counts_from_pub_result(pub_result) for pub_result in result]
    return summarize_feature_counts(per_feature_counts, input_bits=input_bits, shots=shots)


def run_repetition_code_on_ibm(
    *, token: str, crn: str, logical_bit: int, backend_name: str | None = None, shots: int = 256
) -> QuantumRunResult:
    """Submit one 3-qubit repetition-code circuit to IBM Quantum Platform."""
    from qiskit import transpile
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

    service = QiskitRuntimeService(channel="ibm_cloud", token=token, instance=crn)
    backend = service.backend(backend_name) if backend_name else service.least_busy(operational=True, simulator=False)
    circuit = transpile(build_repetition_circuit(logical_bit), backend)
    sampler = Sampler(mode=backend)
    job = sampler.run([circuit], shots=shots)
    counts = _counts_from_sampler_result(job.result())

    logical_counts = Counter()
    for bitstring, count in counts.items():
        # Qiskit displays classical bits as c2c1c0; majority is invariant to order.
        bits = [int(ch) for ch in bitstring.replace(" ", "")]
        if len(bits) != 3:
            continue
        logical_counts[decode_repetition_code(bits)] += count
    total = sum(logical_counts.values()) or shots
    p1 = logical_counts[1] / total
    corrected = int(p1 >= 0.5)
    summary = summarize_repetition_counts(counts, logical_bit=logical_bit, shots=shots)
    return QuantumRunResult(
        backend=backend.name,
        shots=shots,
        counts=counts,
        logical_probability_1=p1,
        corrected_logical_bit=corrected,
        note="3-qubit repetition code + majority vote (single bit-flip 오류 완화)",
        summary=summary,
    )
