from __future__ import annotations

import base64
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from .core import FEATURE_NAMES, Feature, validate_features


class FeatureItem(BaseModel):
    name: str
    value: float = Field(ge=0.0, le=1.0)
    description: str = Field(default="")


class FeatureExtraction(BaseModel):
    features: list[FeatureItem] = Field(min_length=5, max_length=5)
    summary: str = ""


FEATURE_SCHEMA_HINT = f"""
Return JSON with exactly these five features, in this order: {', '.join(FEATURE_NAMES)}.
Each value must be a float from 0.0 to 1.0, estimated only from the uploaded artwork.
composition_balance=구도 균형, colorfulness=색채 풍부도, brightness=밝기,
contrast=명암 대비, texture=표면/붓질 질감. Include a short Korean description for each.
"""


@tool
def extract_five_image_features(image_bytes: bytes) -> dict[str, Any]:
    """GPT Vision으로 업로드된 미술품 이미지에서 정확히 5개 feature를 추출합니다."""
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured = model.with_structured_output(FeatureExtraction)
    encoded = base64.b64encode(image_bytes).decode("ascii")
    message = HumanMessage(content=[
        {"type": "text", "text": FEATURE_SCHEMA_HINT},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
    ])
    try:
        result = structured.invoke([
            SystemMessage(content="너는 미술품 이미지 feature 엔지니어다. 반드시 지정된 JSON 스키마만 지켜라."),
            message,
        ])
    except Exception as exc:
        detail = str(exc)
        if "401" in detail or "invalid_api_key" in detail or "Incorrect API key" in detail:
            raise RuntimeError(
                "OpenAI API 인증 실패입니다. /Users/kangsikseo/Desktop/.env의 "
                "OPENAI_API_KEY를 platform.openai.com에서 발급한 유효한 키로 교체하세요. "
                "현재 키는 OpenAI API에서 거부되었습니다."
            ) from exc
        raise
    features = [Feature(name=x.name, value=float(x.value), description=x.description) for x in result.features]
    validate_features(features)
    return {"features": [f.__dict__ for f in features], "summary": result.summary}


def extract_features(image_bytes: bytes) -> FeatureExtraction:
    # @tool은 반드시 named dict 입력을 받는다.
    payload = extract_five_image_features.invoke({"image_bytes": image_bytes})
    return FeatureExtraction.model_validate(payload)
