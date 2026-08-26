from quantum_agent.qec import summarize_repetition_counts


def test_repetition_summary_reports_pre_and_post_correction_metrics():
    summary = summarize_repetition_counts({"111": 209, "011": 45, "101": 2}, logical_bit=1, shots=256)
    assert summary.normal_code == "111"
    assert summary.normal_count == 209
    assert summary.pre_correction_accuracy == 209 / 256
    assert summary.post_correction_accuracy == 1.0
    assert summary.detected_error_rate == 47 / 256
    assert summary.correction_success_rate == 1.0
    assert summary.error_patterns[:2] == [("011", 45), ("101", 2)]


def test_repetition_summary_does_not_claim_correction_for_two_bit_errors():
    summary = summarize_repetition_counts({"111": 8, "000": 2}, logical_bit=1, shots=10)
    assert summary.post_correction_accuracy == 0.8
    assert summary.correction_success_rate == 0.0
