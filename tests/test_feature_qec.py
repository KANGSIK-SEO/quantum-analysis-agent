from quantum_agent.qec import summarize_feature_counts


def test_feature_correction_preserves_all_input_values():
    summaries = summarize_feature_counts(
        [{"000": 230, "010": 26}, {"111": 220, "011": 36}],
        input_bits=[0, 1],
        shots=256,
    )
    assert len(summaries) == 2
    assert [item.input_bit for item in summaries] == [0, 1]
    assert [item.corrected_bit for item in summaries] == [0, 1]
    assert summaries[0].post_correction_accuracy == 1.0
    assert summaries[1].post_correction_accuracy == 1.0


def test_feature_correction_keeps_two_bit_error_as_uncorrected():
    summaries = summarize_feature_counts(
        [{"000": 8, "011": 2}], input_bits=[0], shots=10
    )
    assert summaries[0].corrected_bit == 0
    assert summaries[0].post_correction_accuracy == 0.8
