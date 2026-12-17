import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any
from tabulate import tabulate
from dotenv import load_dotenv

from app.extractor import GeminiExtractor
from app.schemas import ExtractionResult

load_dotenv()

def run_evaluation(limit: int = 5, mode: str = "both"):
    dataset_path = Path("evals/golden_dataset.json")
    if not dataset_path.exists():
        print(f"Error: Dataset not found at {dataset_path}")
        return

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    dataset = dataset[:limit]
    extractor = GeminiExtractor()

    results: List[Dict[str, Any]] = []

    print(f"\n==================================================")
    print(f" Running Evaluation Suite (Limit: {limit}, Mode: {mode})")
    print(f" Model: {extractor.model_name} | Delay: {extractor.delay_sec}s")
    print(f"==================================================\n")

    for idx, case in enumerate(dataset, 1):
        case_id = case["id"]
        category = case["category"]
        raw_text = case["raw_text"]
        gt = case["expected_ground_truth"]

        print(f"[{idx}/{len(dataset)}] Evaluating case '{case_id}' (Category: {category})...")

        eval_entry = {
            "id": case_id,
            "category": category,
            "baseline": None,
            "validated": None
        }

        if mode in ("baseline", "both"):
            res_base = extractor.extract_baseline(raw_text)
            eval_entry["baseline"] = {
                "schema_pass": res_base.schema_pass,
                "latency_ms": res_base.latency_ms,
                "input_tokens": res_base.input_tokens,
                "output_tokens": res_base.output_tokens,
                "retry_count": res_base.retry_count,
                "issues": res_base.validation_issues
            }

        if mode in ("validated", "both"):
            res_val = extractor.extract_validated(raw_text, max_retries=2)
            eval_entry["validated"] = {
                "schema_pass": res_val.schema_pass,
                "invariant_pass": res_val.invariant_pass,
                "latency_ms": res_val.latency_ms,
                "input_tokens": res_val.input_tokens,
                "output_tokens": res_val.output_tokens,
                "retry_count": res_val.retry_count,
                "issues": res_val.validation_issues
            }

        results.append(eval_entry)

    # Compute metrics summary
    total_docs = len(dataset)
    summary = {
        "total_documents": total_docs,
        "mode": mode,
        "model": extractor.model_name,
        "baseline_schema_pass_rate": 0.0,
        "validated_schema_pass_rate": 0.0,
        "avg_latency_ms": 0.0
    }

    table_data = []
    base_passes = 0
    val_passes = 0
    latencies = []

    for r in results:
        b_pass = r["baseline"]["schema_pass"] if r["baseline"] else False
        v_pass = r["validated"]["schema_pass"] if r["validated"] else False
        if b_pass: base_passes += 1
        if v_pass: val_passes += 1
        
        lat = r["validated"]["latency_ms"] if r["validated"] else (r["baseline"]["latency_ms"] if r["baseline"] else 0.0)
        latencies.append(lat)

        table_data.append([
            r["id"],
            r["category"],
            "PASS" if b_pass else "FAIL",
            "PASS" if v_pass else "FAIL",
            f"{lat:.1f}ms"
        ])

    summary["baseline_schema_pass_rate"] = (base_passes / total_docs) * 100 if total_docs > 0 else 0.0
    summary["validated_schema_pass_rate"] = (val_passes / total_docs) * 100 if total_docs > 0 else 0.0
    summary["p95_latency_ms"] = sorted(latencies)[int(0.95 * len(latencies))] if latencies else 0.0

    print("\n--------------------------------------------------")
    print(" EVALUATION RESULTS SUMMARY")
    print("--------------------------------------------------")
    print(tabulate(table_data, headers=["Case ID", "Category", "Baseline", "Validated", "Latency"], tablefmt="fancy_grid"))
    print(f"\nSchema Pass Rate (Baseline): {summary['baseline_schema_pass_rate']:.1f}%")
    print(f"Schema Pass Rate (Validated): {summary['validated_schema_pass_rate']:.1f}%")
    print(f"P95 Latency: {summary['p95_latency_ms']:.1f} ms")

    report = {
        "summary": summary,
        "results": results
    }

    report_path = Path("evals/latest_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nReport saved successfully to {report_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LLM Structured Extraction Evaluation")
    parser.add_argument("--limit", type=int, default=5, help="Number of test cases to evaluate")
    parser.add_argument("--mode", type=str, default="both", choices=["baseline", "validated", "both"], help="Evaluation mode")
    parser.add_argument("--delay", type=float, default=4.5, help="Inter-request delay override")
    args = parser.parse_args()

    if args.delay:
        os.environ["RATE_LIMIT_DELAY_SEC"] = str(args.delay)

    run_evaluation(limit=args.limit, mode=args.mode)
