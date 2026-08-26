# Quantum Analysis Agent

고객 이미지를 GPT Vision으로 정확히 10개 normalized feature로 변환하고, LangChain tool을 통해 IBM Quantum Platform의 3-qubit repetition code에 입력하여 majority-vote 오류 완화 결과를 Streamlit에 표시합니다.

## 실행

```bash
cd /Users/kangsikseo/Desktop/quantum_analysis_agent
uv sync
env -u PYTHONPATH .venv/bin/streamlit run app.py
```

브라우저: http://localhost:8501

키는 `/Users/kangsikseo/Desktop/.env`에서 읽습니다.

```dotenv
OPENAI_API_KEY=...
IBM_QUANTUM_API_KEY=...
IBM_QUANTUM_CRN=crn:v1:...
```

`IBM_QUANTUM_BACKEND`를 추가하면 특정 backend를 지정할 수 있습니다.

## 설계상 주의

- GPT Vision은 관측 가능한 시각 feature의 휴리스틱 추정값을 만들며, 진품 판정기가 아닙니다.
- 현재 양자 회로는 3-qubit repetition code + majority vote이며 단일 bit-flip 오류 완화 예제입니다.
- 10개 feature 전체를 10개 물리 qubit에 직접 넣는 대신, 각 feature를 0/1로 thresholding하고 전체 이미지 상태를 하나의 logical bit로 요약해 3-qubit QEC 회로에 넣습니다. 이는 IBM 장비 제약을 고려한 실행 가능한 프로토타입입니다.
