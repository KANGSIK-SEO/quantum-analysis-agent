from __future__ import annotations

from dataclasses import dataclass
from time import monotonic, sleep
from typing import Callable, Iterable

from .core import Feature, validate_features


@dataclass(frozen=True)
class QuantumFeatureResult:
    run_index: int
    feature_index: int
    feature_name: str
    value: float
    counts: dict[str, int]
    backend: str
    job_id: str | None
    elapsed_seconds: float
    status: str
    error: str | None = None


def validate_timeout(timeout_seconds: float) -> None:
    if timeout_seconds <= 0 or timeout_seconds > 11:
        raise ValueError("timeout_seconds는 0보다 크고 11초 이하여야 합니다.")


def normalize_measurement_counts(counts: dict[str, int]) -> dict[str, int]:
    return {str(key).replace(" ", ""): int(value) for key, value in counts.items()}


def build_feature_circuits(features: Iterable[Feature]):
    """원본 5개 값을 각각 1큐비트 RY에 직접 넣는다. QEC/repetition 없음."""
    from qiskit import QuantumCircuit

    items = validate_features(features)
    circuits = []
    for feature in items:
        circuit = QuantumCircuit(1, 1)
        circuit.ry(float(feature.value) * 3.141592653589793, 0)
        circuit.measure(0, 0)
        circuits.append(circuit)
    return circuits


def _job_id(job) -> str | None:
    value = getattr(job, "job_id", None)
    return str(value()) if callable(value) else (str(value) if value else None)


def _counts_from_pub_result(pub_result) -> dict[str, int]:
    data = pub_result.data
    for name in ("meas", "c"):
        register = getattr(data, name, None)
        if register is not None and hasattr(register, "get_counts"):
            return normalize_measurement_counts(register.get_counts())
    raise RuntimeError("IBM 결과에서 측정 레지스터를 찾지 못했습니다.")


def _wait_until_running_or_terminal(job):
    while True:
        status = str(job.status()).upper()
        if "RUNNING" in status or any(x in status for x in ("DONE", "ERROR", "CANCEL")):
            return status
        sleep(1.0)


def run_feature_analysis_on_ibm(*, features: Iterable[Feature], token: str, crn: str,
                                repetitions: int = 3, shots: int = 256,
                                backend_name: str | None = None,
                                timeout_seconds: float = 11.0,
                                service_factory: Callable | None = None) -> list[list[QuantumFeatureResult]]:
    validate_timeout(timeout_seconds)
    if repetitions != 3:
        raise ValueError("repetitions는 정확히 3회여야 합니다.")
    if shots < 1:
        raise ValueError("shots는 1 이상이어야 합니다.")
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    items = validate_features(features)
    service = (service_factory or QiskitRuntimeService)(
        channel="ibm_quantum_platform", token=token, instance=crn
    )
    backend = service.backend(backend_name) if backend_name else service.least_busy(operational=True, simulator=False)
    circuits = [generate_preset_pass_manager(optimization_level=1, backend=backend).run(c)
                for c in build_feature_circuits(items)]
    all_runs: list[list[QuantumFeatureResult]] = []

    for run_index in range(1, repetitions + 1):
        job = SamplerV2(mode=backend).run(circuits, shots=shots)
        status = _wait_until_running_or_terminal(job)
        started = monotonic()
        job_key = _job_id(job)
        try:
            result = job.result(timeout=timeout_seconds)
            elapsed = monotonic() - started
            rows = [QuantumFeatureResult(run_index, i, f.name, f.value,
                     _counts_from_pub_result(pub), str(backend.name), job_key,
                     elapsed, "SUCCESS") for i, (f, pub) in enumerate(zip(items, result))]
            all_runs.append(rows)
        except TimeoutError as exc:
            try:
                job.cancel()
            except Exception:
                pass
            elapsed = min(timeout_seconds, monotonic() - started)
            all_runs.append([QuantumFeatureResult(run_index, i, f.name, f.value, {},
                             str(backend.name), job_key, elapsed, "ERROR_TIMEOUT", str(exc))
                             for i, f in enumerate(items)])
        except Exception as exc:
            elapsed = monotonic() - started
            all_runs.append([QuantumFeatureResult(run_index, i, f.name, f.value, {},
                             str(backend.name), job_key, elapsed, "ERROR", f"{type(exc).__name__}: {exc}")
                             for i, f in enumerate(items)])
    return all_runs
