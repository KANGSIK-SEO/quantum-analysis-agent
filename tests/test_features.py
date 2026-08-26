from quantum_agent.features import extract_five_image_features


def test_langchain_tool_accepts_named_image_bytes_input():
    parsed = extract_five_image_features.args_schema.model_validate({"image_bytes": b"jpeg"})
    assert parsed.image_bytes == b"jpeg"
