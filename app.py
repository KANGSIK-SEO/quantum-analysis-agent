from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from quantum_agent.core import Feature
from quantum_agent.features import extract_features
from quantum_agent.quantum import build_feature_circuits, run_feature_analysis_on_ibm

ENV_PATH = Path("/Users/kangsikseo/Desktop/.env")
RESULT_DIR = Path("/Users/kangsikseo/Desktop/quantum_analysis_results")
load_dotenv(ENV_PATH, override=False)

# Streamlit Cloud는 로컬 .env 대신 st.secrets를 사용하므로 환경변수처럼 주입합니다.
for _key in ("OPENAI_API_KEY", "IBM_QUANTUM_API_KEY", "IBM_QUANTUM_CRN", "IBM_QUANTUM_BACKEND"):
    if not os.getenv(_key):
        try:
            _value = st.secrets.get(_key)
            if _value:
                os.environ[_key] = str(_value)
        except Exception:
            pass

st.set_page_config(page_title="Evollard Quantum Art Agent", page_icon="⚛️", layout="wide")
st.title("⚛️ Evollard 양자컴퓨팅 미술품 이미지 분석 에이전트")
st.caption("고객 이미지 → LangChain + GPT Vision 5개 feature → IBM Quantum 실기기 3회")

with st.sidebar:
    st.header("실기기 실행 설정")
    backend_name = st.text_input("IBM backend (비워두면 least busy real hardware)", os.getenv("IBM_QUANTUM_BACKEND", ""))
    shots = st.number_input("Shots / run", min_value=64, max_value=4096, value=256, step=64)
    st.info("Cloud 배포 시 OPENAI_API_KEY, IBM_QUANTUM_API_KEY, IBM_QUANTUM_CRN을 Streamlit Secrets에 등록합니다.")
    st.warning("각 QPU 실행은 최대 11초입니다. 초과하면 ERROR_TIMEOUT이며 simulator로 대체하지 않습니다.")

uploaded = st.file_uploader("고객 그림 이미지를 업로드하세요", type=["png", "jpg", "jpeg", "webp"])
if not uploaded:
    st.info("이미지를 업로드하면 분석 실행 버튼이 나타납니다.")
    st.stop()

st.image(uploaded, caption=uploaded.name, use_container_width=True)
if not st.button("이미지 분석 실행", type="primary", use_container_width=True):
    st.stop()

required = ("OPENAI_API_KEY", "IBM_QUANTUM_API_KEY", "IBM_QUANTUM_CRN")
missing = [key for key in required if not os.getenv(key)]
if missing:
    st.error(f"필수 환경변수가 없습니다: {', '.join(missing)}")
    st.stop()

try:
    with st.spinner("1/3 GPT Vision + LangChain이 정확히 5개 feature를 추출하는 중..."):
        extraction = extract_features(uploaded.getvalue())
    rows = [item.model_dump() for item in extraction.features]
    st.subheader("1. GPT Vision 추출 feature 5개")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.write("**이미지 요약:**", extraction.summary)

    features = [Feature(**row) for row in rows]
    st.subheader("2. 생성된 Qiskit 회로")
    st.caption("원본 정규화 값 5개를 각각 1큐비트 RY 회전으로 직접 전달합니다. 오류정정·repetition·다수결 없음.")
    st.code("\n\n".join(str(c) for c in build_feature_circuits(features)), language="text")

    with st.spinner("2/3 IBM Quantum 실기기에서 동일 회로를 3회 실행하는 중..."):
        runs = run_feature_analysis_on_ibm(
            features=features, token=os.environ["IBM_QUANTUM_API_KEY"],
            crn=os.environ["IBM_QUANTUM_CRN"], repetitions=3, shots=int(shots),
            backend_name=backend_name or None, timeout_seconds=11.0,
        )

    st.subheader("3. 실기기 raw 결과")
    report_lines = ["=" * 72, "Evollard Quantum Art Analysis", f"image={uploaded.name}",
                    f"created={datetime.now().isoformat(timespec='seconds')}", ""]
    for run_index, result_rows in enumerate(runs, start=1):
        st.markdown(f"**Run {run_index}**")
        data = [r.__dict__ for r in result_rows]
        st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)
        report_lines += [f"[RUN {run_index}]"]
        for item in result_rows:
            report_lines.append(str(item))
        if any(r.status != "SUCCESS" for r in result_rows):
            st.error(f"Run {run_index}: 11초 제한 초과/실기기 오류. simulator 대체 없음.")
    report_lines.append("=" * 72)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = RESULT_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{Path(uploaded.name).stem}.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    st.success(f"결과 TXT 저장 완료: {report_path}")
    st.download_button("결과 TXT 다운로드", report_path.read_bytes(), file_name=report_path.name, mime="text/plain")
    st.warning("이 결과는 진품/가품을 단독 확정하지 않는 보조 분석입니다.")
except RuntimeError as exc:
    st.error(str(exc))
except Exception as exc:
    st.exception(exc)
