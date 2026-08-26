from __future__ import annotations

import base64
from typing import Any

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .core import Feature, validate_features


class FeatureItem(BaseModel):
    name: str = Field(description="Feature name in English snake_case")
    value: float = Field(ge=0.0, le=1.0, description="Normalized value from 0 to 1")
    description: str = Field(description="Short Korean explanation")


class FeatureExtraction(BaseModel):
    features: list[FeatureItem] = Field(min_length=10, max_length=10)
    summary: str = Field(description="Short Korean visual summary")


FEATURE_SCHEMA_HINT = """
Return exactly 10 normalized visual features. Use these names in order:
composition_balance, colorfulness, brightness, contrast, saturation,
texture, fine_detail, spatial_complexity, damage_like_regions,
overall_visual_confidence.
Values must be floats between 0 and 1. Estimate from the uploaded image only.
"""


@tool
def extract_10_image_features(image_bytes: bytes) -> dict[str, Any]:
    """Extract exactly 10 normalized visual features from an uploaded image with GPT Vision."""
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured = model.with_structured_output(FeatureExtraction)
    encoded = base64.b64encode(image_bytes).decode("ascii")
    message = HumanMessage(content=[
        {"type": "text", "text": FEATURE_SCHEMA_HINT},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
    ])
    result = structured.invoke([
        SystemMessage(content="너는 이미지 분석용 feature 엔지니어다. 반드시 JSON 스키마를 지켜라."),
        message,
    ])
    features = [Feature(name=x.name, value=float(x.value), description=x.description) for x in result.features]
    validate_features(features)
    return {"features": [f.__dict__ for f in features], "summary": result.summary}


def extract_features(image_bytes: bytes) -> FeatureExtraction:
    # LangChain tools validate structured input; raw bytes causes a Pydantic
    # "Input should be a valid dictionary" error.
    payload = extract_10_image_features.invoke({"image_bytes": image_bytes})
    return FeatureExtraction.model_validate(payload)
