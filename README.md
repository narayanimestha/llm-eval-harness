# LLM Evaluation & Validation Harness

**Created by Narayani Mestha**

A robust, production-grade LLM evaluation and self-correction harness built for structured data extraction (e.g., GST / business invoices), featuring strict Pydantic schema validation, business invariant checks, automated multi-turn self-correction loops, and an interactive FastAPI dashboard UI.

---

## 🏛️ Architecture & Overview

`
 [Raw Document Text]
        │
        ▼
 ┌───────────────┐        API / Prompt        ┌─────────────────────┐
 │ Gemini Model  │ ─────────────────────────► │ Structured Output   │
 │ (Flash Lite)  │                            │ (Pydantic Schema)   │
 └───────────────┘                            └─────────────────────┘
                                                         │
                                                         ▼
                                              ┌─────────────────────┐
                                              │ Business Invariant  │
                                              │ & Tax Math Checks   │
                                              └─────────────────────┘
                                                │                 │
                                       [Pass]   │                 │ [Fail / Issues]
                                                ▼                 ▼
                                        [Final Valid Data]  [Self-Correction Loop]
                                                                  │
                                                                  ▼
                                                      [Feedback Prompt to LLM]
`

### Key Features
1. **Pydantic Schema Enforcement**: Guarantees type safety and structural correctness using native Gemini structured outputs (
esponse_schema).
2. **Deterministic Business Invariants**: Validates financial arithmetic rules (line item totals = subtotal, CGST + SGST + IGST = tax amount, subtotal + tax - discount = total amount).
3. **Automated Self-Correction**: When invariant or extraction errors occur, the harness feeds the exact failure reasons back to the model in an iterative feedback loop to auto-correct.
4. **Comprehensive Evaluation Suite**: Evaluates a curated golden dataset across categories (clean, OCR typos, missing fields, math mismatches, prompt injection) and outputs structured benchmark reports (evals/latest_report.json).
5. **Interactive Dashboard UI**: Built with FastAPI and Tailwind CSS featuring summary KPI cards, per-case evaluation results table, and a Live Extraction Tester.

---

## 🚀 Setup & Run Instructions

> **Note on Windows Execution**: On Windows PowerShell / Command Prompt, always execute python commands using python -m (e.g., python -m uvicorn, python -m pytest) to ensure correct virtual environment and package module path resolution without .exe path wrappers.

### 1. Install Dependencies
`ash
python -m pip install -r requirements.txt
`

### 2. Configure Environment
Create a .env file in the root directory and set your Gemini API key:
`env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
RATE_LIMIT_DELAY_SEC=4.5
`

### 3. Run Unit Tests
Validate the validation and invariant logic:
`ash
python -m pytest -v
`

### 4. Run Evaluation Benchmark
Execute the evaluation suite against the golden dataset (e.g., limit 5 cases):
`ash
python -m evals.run_eval --limit 5
`

### 5. Launch the FastAPI Dashboard
Start the web dashboard server:
`ash
python -m uvicorn app.main:app --reload
`
Open your browser at http://127.0.0.1:8000 to explore the dashboard, KPI cards, benchmark evaluation results table, and live extraction tester.

---

## 📊 Benchmark Results Summary

According to the latest evaluation run (evals/latest_report.json):

- **Total Documents Evaluated**: 5 cases (Clean, OCR Typos, Missing Fields, Math Mismatch, Prompt Injection)
- **Model**: gemini-3.5-flash-lite
- **Baseline Schema Pass Rate**: 100.0%
- **Validated Schema & Invariant Pass Rate**: 100.0% (with self-correction successfully auto-resolving edge cases like math mismatches)
- **P95 Latency**: ~8,807.6 ms (inclusive of rate limit pacing and self-correction retry turns)

---

**Author**: Narayani Mestha
