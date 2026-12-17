import os
import time
import random
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from app.schemas import InvoiceExtraction

load_dotenv()

try:
    from app.schemas import ExtractionResult as _SchemaExtractionResult  # type: ignore
except ImportError:
    _SchemaExtractionResult = None


@dataclass
class ExtractionResult:
    schema_pass: bool
    invariant_pass: bool = False
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    retry_count: int = 0
    validation_issues: List[str] = field(default_factory=list)
    data: Optional[Dict[str, Any]] = None


class GeminiExtractor:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        delay_sec: Optional[float] = None,
    ) -> None:
        load_dotenv()
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError("GEMINI_API_KEY is missing from environment / .env")

        self.model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        env_delay = os.getenv("RATE_LIMIT_DELAY_SEC", "4.5")
        self.delay_sec = float(delay_sec if delay_sec is not None else env_delay)
        self.client = genai.Client(api_key=resolved_key)
        self._last_request_time: Optional[float] = None

    def _wait_for_rate_limit(self) -> None:
        if self.delay_sec > 0 and self._last_request_time is not None:
            elapsed = time.monotonic() - self._last_request_time
            remaining = self.delay_sec - elapsed
            if remaining > 0:
                time.sleep(remaining)

    def _call_with_backoff(
        self,
        prompt: str,
        config: types.GenerateContentConfig,
        max_retries: int = 3,
    ) -> tuple[Any, float, int, int, int]:
        retries = 0
        total_input = 0
        total_output = 0
        start = time.perf_counter()

        while True:
            self._wait_for_rate_limit()
            self._last_request_time = time.monotonic()
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                usage = getattr(response, "usage_metadata", None)
                if usage is not None:
                    total_input += int(getattr(usage, "prompt_token_count", 0) or 0)
                    total_output += int(getattr(usage, "candidates_token_count", 0) or 0)
                return response, elapsed_ms, total_input, total_output, retries
            except Exception as exc:
                msg = str(exc)
                is_429 = "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower()
                if is_429 and retries < max_retries:
                    retries += 1
                    sleep_s = min(60.0, (2 ** retries) + random.uniform(0.2, 1.0))
                    time.sleep(sleep_s)
                    continue
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                raise RuntimeError(f"Gemini API error after {retries} retries: {msg}") from exc

    @staticmethod
    def _check_invariants(invoice: InvoiceExtraction) -> List[str]:
        issues: List[str] = []
        q = Decimal("0.01")

        if invoice.line_items:
            items_sum = sum(
                (item.total_price for item in invoice.line_items),
                start=Decimal("0"),
            )
            if invoice.subtotal > Decimal("0") and abs(items_sum - invoice.subtotal) > q:
                issues.append(
                    f"Line items sum ({items_sum}) != subtotal ({invoice.subtotal})"
                )

        tax_parts_sum = (
            invoice.cgst_amount + invoice.sgst_amount + invoice.igst_amount
        )
        if (
            tax_parts_sum > Decimal("0")
            and invoice.tax_amount > Decimal("0")
            and abs(tax_parts_sum - invoice.tax_amount) > q
        ):
            issues.append(
                f"CGST+SGST+IGST ({tax_parts_sum}) != tax_amount ({invoice.tax_amount})"
            )

        expected_total = invoice.subtotal + invoice.tax_amount - invoice.discount_amount
        if invoice.total_amount > Decimal("0") and abs(expected_total - invoice.total_amount) > q:
            issues.append(
                f"Subtotal+Tax-Discount ({expected_total}) != total_amount ({invoice.total_amount})"
            )

        return issues

    def extract_baseline(self, raw_text: str) -> ExtractionResult:
        prompt = (
            "Extract invoice details from the text below and return JSON matching "
            "the requested schema. Use null for missing strings and 0 for missing numbers.\n\n"
            f"TEXT:\n{raw_text}"
        )
        config = types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=InvoiceExtraction,
        )

        try:
            response, latency_ms, in_tok, out_tok, retries = self._call_with_backoff(
                prompt, config, max_retries=2
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, InvoiceExtraction):
                invoice = parsed
            elif getattr(response, "text", None):
                invoice = InvoiceExtraction.model_validate_json(response.text)
            else:
                return ExtractionResult(
                    schema_pass=False,
                    invariant_pass=False,
                    latency_ms=latency_ms,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    retry_count=retries,
                    validation_issues=["Empty response from model"],
                )

            issues = self._check_invariants(invoice)
            return ExtractionResult(
                schema_pass=True,
                invariant_pass=(len(issues) == 0),
                latency_ms=latency_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                retry_count=retries,
                validation_issues=issues,
                data=invoice.model_dump(mode="json"),
            )
        except (ValidationError, ValueError, RuntimeError, InvalidOperation) as exc:
            return ExtractionResult(
                schema_pass=False,
                invariant_pass=False,
                validation_issues=[str(exc)],
            )

    def extract_validated(self, raw_text: str, max_retries: int = 2) -> ExtractionResult:
        feedback = ""
        total_latency = 0.0
        total_in = 0
        total_out = 0
        total_retries = 0
        last_issues: List[str] = []

        for attempt in range(max_retries + 1):
            correction_note = (
                f"\n\nPrevious attempt had validation/math issues—fix them accurately:\n{feedback}"
                if feedback
                else ""
            )
            prompt = (
                "You are a precision invoice data extractor. Extract structured fields accurately "
                "and ensure numeric amounts, line item totals, GST/tax figures, and grand total "
                "are consistent with the source text."
                f"{correction_note}\n\nTEXT:\n{raw_text}"
            )
            config = types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=InvoiceExtraction,
            )

            try:
                response, latency_ms, in_tok, out_tok, api_retries = self._call_with_backoff(
                    prompt, config, max_retries=2
                )
                total_latency += latency_ms
                total_in += in_tok
                total_out += out_tok
                total_retries += api_retries + (1 if attempt > 0 else 0)

                parsed = getattr(response, "parsed", None)
                if isinstance(parsed, InvoiceExtraction):
                    invoice = parsed
                elif getattr(response, "text", None):
                    invoice = InvoiceExtraction.model_validate_json(response.text)
                else:
                    last_issues = ["Empty response from model"]
                    feedback = "; ".join(last_issues)
                    continue

                issues = self._check_invariants(invoice)
                if not issues:
                    return ExtractionResult(
                        schema_pass=True,
                        invariant_pass=True,
                        latency_ms=total_latency,
                        input_tokens=total_in,
                        output_tokens=total_out,
                        retry_count=total_retries,
                        validation_issues=[],
                        data=invoice.model_dump(mode="json"),
                    )

                last_issues = issues
                feedback = "; ".join(issues)
            except (ValidationError, ValueError, RuntimeError, InvalidOperation) as exc:
                total_retries += 1
                last_issues = [str(exc)]
                feedback = str(exc)

        return ExtractionResult(
            schema_pass=True,
            invariant_pass=False,
            latency_ms=total_latency,
            input_tokens=total_in,
            output_tokens=total_out,
            retry_count=total_retries,
            validation_issues=last_issues,
        )
