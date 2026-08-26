from __future__ import annotations

import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from quantum_agent.core import Feature, features_to_qubit_bits
from quantum_agent.features import extract_features
from quantum_agent.qec import run_feature_repetition_codes_on_ibm

load_dotenv("/Users/kangsikseo/Desktop/.env")

st.set_page_config(page_title="Quantum Image Analysis Agent", page_icon="⚛️", layout="wide")
st.title("⚛️ 양자컴퓨팅 분석 도우미")
st.caption("LangChain + GPT Vision으로 10개 feature를 추출하고, IBM Quantum에서 feature별 3-qubit 오류정정을 실행합니다.")

with st.sidebar:
    st.header("IBM Quantum 설정")
    backend_name = st.text_input("Backend (비워두면 least busy)", value=os.getenv("IBM_QUANTUM_BACKEND", ""))
    shots = st.number_input("Shots", min_value=64, max_value=4096, value=256, step=64)
    st.info("API key/CRN은 Desktop/.env에서만 읽으며 화면에 표시하지 않습니다.")

uploaded = st.file_uploader("분석할 고객 이미지를 업로드하세요", type=["png", "jpg", "jpeg", "webp"])

if uploaded:
    st.image(uploaded, caption=uploaded.name, width="stretch")
    if st.button("이미지 분석 실행", type="primary", width="stretch"):
        if not os.getenv("OPENAI_API_KEY"):
            st.error("OPENAI_API_KEY가 /Users/kangsikseo/Desktop/.env에 없습니다.")
            st.stop()
        if not os.getenv("IBM_QUANTUM_API_KEY") or not os.getenv("IBM_QUANTUM_CRN"):
            st.error("IBM_QUANTUM_API_KEY 또는 IBM_QUANTUM_CRN이 .env에 없습니다.")
            st.stop()

        try:
            with st.spinner("GPT Vision + LangChain으로 10개 feature 추출 중..."):
                extraction = extract_features(uploaded.getvalue())
            st.subheader("1. GPT Vision feature 추출 결과")
            feature_rows = [f.model_dump() for f in extraction.features]
            st.dataframe(pd.DataFrame(feature_rows), width="stretch", hide_index=True)
            st.write("**이미지 요약:**", extraction.summary)

            values = [Feature(**row) for row in feature_rows]
            bits = features_to_qubit_bits(values)
            st.subheader("2. IBM Quantum feature별 오류정정 분석")
            st.write(f"10개 feature를 각각 독립적인 3-qubit repetition code로 실행합니다. 입력 bits: **{bits}**")

            with st.spinner("IBM Quantum Platform에서 feature별 오류정정 회로 실행 중..."):
                feature_results = run_feature_repetition_codes_on_ibm(
                    token=os.environ["IBM_QUANTUM_API_KEY"],
                    crn=os.environ["IBM_QUANTUM_CRN"],
                    input_bits=bits,
                    backend_name=backend_name or None,
                    shots=int(shots),
                )

            average_pre = sum(item.pre_correction_accuracy for item in feature_results) / len(feature_results)
            average_post = sum(item.post_correction_accuracy for item in feature_results) / len(feature_results)
            corrected_bits = [item.corrected_bit for item in feature_results]
            col1, col2, col3 = st.columns(3)
            col1.metric("보정 전 평균 정확도", f"{average_pre:.2%}")
            col2.metric("보정 후 평균 정확도", f"{average_post:.2%}")
            col3.metric("보정 feature 수", f"{len(corrected_bits)}개")

            st.code("\n".join([
                f"입력 특징:  [{','.join(map(str, bits))}]",
                f"보정 특징:  [{','.join(map(str, corrected_bits))}]",
                f"측정 횟수:  {int(shots)} / feature",
                f"feature별 보정 전 평균 정확도: {average_pre:.2%}",
                f"feature별 보정 후 평균 정확도: {average_post:.2%}",
                "각 feature의 원본 value와 보정 bit를 아래 표에 유지했습니다.",
            ]))

            feature_result_rows = []
            for feature, result in zip(feature_rows, feature_results):
                feature_result_rows.append({
                    "feature": feature["name"],
                    "원본 value": feature["value"],
                    "입력 bit": result.input_bit,
                    "보정 bit": result.corrected_bit,
                    "보정 전 정확도": result.pre_correction_accuracy,
                    "보정 후 정확도": result.post_correction_accuracy,
                    "측정 counts": result.counts,
                })
            st.write("**feature별 보정 결과 — 원본 10개 값 유지**")
            st.dataframe(pd.DataFrame(feature_result_rows), width="stretch", hide_index=True)
            st.warning("주의: 3-qubit repetition code는 각 feature의 단일 bit-flip 오류를 완화합니다. 이미지 진위·가치는 이 결과만으로 판단하면 안 됩니다.")
        except Exception as exc:
            st.exception(exc)
else:
    st.info("이미지를 업로드하면 분석 버튼이 나타납니다.")
