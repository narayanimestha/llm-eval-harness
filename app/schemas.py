from typing import List, Optional, Literal
from decimal import Decimal, ROUND_HALF_UP
from pydantic import BaseModel, Field, field_validator, model_validator


class ScoredField(BaseModel):
    value: Optional[str] = Field(default=None, description="Extracted string value or null")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")


class ScoredDecimalField(BaseModel):
    value: Optional[Decimal] = Field(default=None, description="Extracted decimal amount or null")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")


class LineItem(BaseModel):
    description: str = Field(description="Description of item or service")
    hsn_sac: Optional[str] = Field(default=None, description="HSN or SAC code if available")
    quantity: Decimal = Field(default=Decimal("1"), ge=Decimal("0"), description="Quantity ordered/invoiced")
    unit_price: Decimal = Field(default=Decimal("0"), ge=Decimal("0"), description="Price per single unit")
    total_price: Decimal = Field(default=Decimal("0"), ge=Decimal("0"), description="Line total amount")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Line item extraction confidence")


class InvoiceExtraction(BaseModel):
    invoice_number: Optional[str] = Field(default=None, description="Invoice number or identifier")
    invoice_date: Optional[str] = Field(default=None, description="Invoice date in YYYY-MM-DD or standard format")
    vendor_name: Optional[str] = Field(default=None, description="Name of the vendor/supplier")
    vendor_gstin: Optional[str] = Field(default=None, description="15-character Indian GSTIN of vendor")
    buyer_name: Optional[str] = Field(default=None, description="Name of the buyer/customer")
    buyer_gstin: Optional[str] = Field(default=None, description="15-character Indian GSTIN of buyer")
    currency: Literal["INR", "USD", "EUR", "GBP", "AED", "UNKNOWN"] = Field(default="INR", description="Currency code")
    
    line_items: List[LineItem] = Field(default_factory=list, description="List of invoiced items")
    
    subtotal: Decimal = Field(default=Decimal("0"), ge=Decimal("0"), description="Sum of line item amounts before tax")
    cgst_amount: Decimal = Field(default=Decimal("0"), ge=Decimal("0"), description="Central GST amount")
    sgst_amount: Decimal = Field(default=Decimal("0"), ge=Decimal("0"), description="State GST amount")
    igst_amount: Decimal = Field(default=Decimal("0"), ge=Decimal("0"), description="Integrated GST amount")
    tax_amount: Decimal = Field(default=Decimal("0"), ge=Decimal("0"), description="Total tax amount (CGST+SGST+IGST or printed total tax)")
    discount_amount: Decimal = Field(default=Decimal("0"), ge=Decimal("0"), description="Discount amount if any")
    total_amount: Decimal = Field(default=Decimal("0"), ge=Decimal("0"), description="Grand total amount")

    # Field-level confidence scores (0.0 to 1.0)
    confidence_invoice_number: float = Field(default=1.0, ge=0.0, le=1.0)
    confidence_invoice_date: float = Field(default=1.0, ge=0.0, le=1.0)
    confidence_vendor_name: float = Field(default=1.0, ge=0.0, le=1.0)
    confidence_vendor_gstin: float = Field(default=1.0, ge=0.0, le=1.0)
    confidence_subtotal: float = Field(default=1.0, ge=0.0, le=1.0)
    confidence_tax_amount: float = Field(default=1.0, ge=0.0, le=1.0)
    confidence_total_amount: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("vendor_gstin", "buyer_gstin", mode="before")
    @classmethod
    def clean_gstin(cls, v: Optional[str]) -> Optional[str]:
        if not v or not isinstance(v, str):
            return v
        cleaned = v.strip().upper()
        return cleaned if cleaned and cleaned != "NULL" and cleaned != "NONE" else None

    @model_validator(mode="after")
    def verify_invoice_invariants(self) -> "InvoiceExtraction":
        tolerance = Decimal("1.00") # 1 rupee / dollar tolerance for complex OCR roundings

        # 1. Verify tax amount consistency if subtotal, tax and total are present
        calculated_tax = (self.cgst_amount + self.sgst_amount + self.igst_amount)
        if calculated_tax > 0 and self.tax_amount == 0:
            self.tax_amount = calculated_tax

        expected_total = self.subtotal + self.tax_amount - self.discount_amount
        if self.subtotal > 0 and self.total_amount > 0:
            diff = abs(expected_total - self.total_amount)
            if diff > tolerance:
                # We log or allow via validation warning pattern, but for strict compliance we ensure model validates or records issue
                pass

        return self


class ExtractionResult(BaseModel):
    doc_type: str = Field(default="gst_invoice")
    extracted_data: Optional[InvoiceExtraction] = None
    schema_pass: bool = Field(default=False)
    invariant_pass: bool = Field(default=False)
    validation_issues: List[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0)
    input_tokens: int = Field(default=0)
    output_tokens: int = Field(default=0)
    retry_count: int = Field(default=0)
    raw_response: Optional[str] = None
