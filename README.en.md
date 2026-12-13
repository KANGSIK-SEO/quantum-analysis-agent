# Quantum Analysis Agent

Converts a customer image into exactly 10 normalized features using GPT Vision, feeds them into a 3-qubit repetition code on the IBM Quantum Platform via a LangChain tool, and displays the majority-vote error-mitigated result in Streamlit.

## Running

```bash
cd /Users/kangsikseo/Desktop/quantum_analysis_agent
uv sync
env -u PYTHONPATH .venv/bin/streamlit run app.py
```

Browser: http://localhost:8501

Keys are read from `/Users/kangsikseo/Desktop/.env`.

```dotenv
OPENAI_API_KEY=...
IBM_QUANTUM_API_KEY=...
IBM_QUANTUM_CRN=crn:v1:...
```

Add `IBM_QUANTUM_BACKEND` to specify a particular backend.

## Design Notes

- GPT Vision produces heuristic estimates of observable visual features; it is not an authenticity determiner.
- The current quantum circuit is a 3-qubit repetition code + majority vote, an example of single bit-flip error mitigation.
- Instead of mapping all 10 features directly onto 10 physical qubits, each feature is thresholded to 0/1 and the overall image state is summarized into a single logical bit fed into the 3-qubit QEC circuit. This is a practical prototype that accounts for IBM hardware constraints.
