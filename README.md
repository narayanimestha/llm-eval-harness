# LLM Evaluation & Validation Harness
https://llm-eval-harness-wr1w.onrender.com/

A domain-specific LLM extraction evaluation and validation harness for Indian GST invoices, built by Narayani Mestha. It pairs structured Gemini extraction with Pydantic schema checks, deterministic arithmetic/tax invariants, self-correction retries, batch benchmarking, CSV export, and a live inspection UI.

## What This Project Actually Is
- **Scope:** A focused **GST invoice extraction eval & validation harness** (Baseline vs. Validated mode comparison), not a general-purpose multi-provider evaluation platform.
- **Safety posture:** Deterministic math/tax invariants act as a hard release gate; invoices that still fail invariants after retries are quarantined (`extracted_data: null`) with explicit `validation_issues` rather than silently exported as clean records.

## Key Features
- **Baseline vs. Validated Extraction:** Compare raw structured Gemini output against self-correcting extraction with retry tracking (`retry_count`), token counts, and latency metrics.
- **Deterministic Invariants & Pytest Suite:** Validates line-item sums against subtotals, CGST/SGST vs. IGST consistency, tax/total math, and resistance to OCR typos, math mismatches, and prompt injections.
- **Batch Evaluation Harness:** Runs `evals/golden_dataset.json` through `evals/run_eval.py` to compute schema pass rate, invariant pass rate, P95 latency, and per-case failure reasons into `evals/latest_report.json`.
- **UTF-8 BOM CSV Export:** `/api/export-csv` exports verified invoice records cleanly for Excel and spreadsheet workflows.
- **Live Tester & Dashboard:** FastAPI-served web UI with sample presets (**Clean Invoice**, **OCR Typos**, **Math Mismatch**, **Prompt Injection**), discrepancy banners, and report inspection.

## Tech Stack
- **Backend & Validation:** FastAPI, Uvicorn, Pydantic, Python
- **LLM Engine:** Gemini (structured extraction in validated mode)
- **Testing & Evals:** Pytest, custom golden dataset & runner (`evals/run_eval.py`)
- **Deployment:** GitHub (`narayanimestha/llm-eval-harness`) + Render Web Service (free tier)

## Repository Layout
```text
llm-eval-harness/
├── app/
│   ├── main.py              # FastAPI routes, UI serving, /api/export-csv
│   └── ...                  # Extraction engine, schemas, invariant validators
├── evals/
│   ├── golden_dataset.json  # GST invoice cases + adversarial scenarios + ground truth
│   └── run_eval.py          # Batch evaluation runner -> evals/latest_report.json
├── tests/
│   └── test_invariants.py   # Deterministic invariant & edge-case tests
└── requirements.txt
