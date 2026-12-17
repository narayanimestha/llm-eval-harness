from decimal import Decimal
from fastapi.testclient import TestClient
from app.extractor import GeminiExtractor
from app.main import app
from app.schemas import InvoiceExtraction, LineItem

client = TestClient(app)


def test_invariants_pass_for_valid_invoice():
    inv = InvoiceExtraction(
        invoice_number="INV-100",
        subtotal=Decimal("1000.00"),
        cgst_amount=Decimal("90.00"),
        sgst_amount=Decimal("90.00"),
        igst_amount=Decimal("0.00"),
        tax_amount=Decimal("180.00"),
        discount_amount=Decimal("0.00"),
        total_amount=Decimal("1180.00"),
        line_items=[
            LineItem(
                description="Item A",
                quantity=Decimal("2"),
                unit_price=Decimal("500.00"),
                total_price=Decimal("1000.00"),
            )
        ],
    )
    assert GeminiExtractor._check_invariants(inv) == []


def test_invariants_catch_total_mismatch():
    inv = InvoiceExtraction(
        invoice_number="INV-101",
        subtotal=Decimal("5000.00"),
        tax_amount=Decimal("900.00"),
        discount_amount=Decimal("0.00"),
        total_amount=Decimal("6000.00"),
        line_items=[],
    )
    issues = GeminiExtractor._check_invariants(inv)
    assert len(issues) >= 1


def test_invariants_catch_line_items_sum_mismatch():
    inv = InvoiceExtraction(
        invoice_number="INV-102",
        subtotal=Decimal("2000.00"),
        tax_amount=Decimal("0.00"),
        total_amount=Decimal("2000.00"),
        line_items=[
            LineItem(
                description="Widget",
                quantity=Decimal("2"),
                unit_price=Decimal("500.00"),
                total_price=Decimal("1000.00"),
            )
        ],
    )
    issues = GeminiExtractor._check_invariants(inv)
    assert any("Line items sum" in msg for msg in issues)


def test_export_csv_flags_discrepancies():
    payload = {
        "extracted_data": {
            "invoice_number": "INV-5543",
            "invoice_date": "2026-02-10",
            "vendor_name": "Apex Hardware",
            "vendor_gstin": "08AAAAA0000A1Z5",
            "subtotal": "5000.00",
            "tax_amount": "900.00",
            "total_amount": "6000.00",
            "line_items": [
                {
                    "description": "Steel Rods",
                    "quantity": "10",
                    "unit_price": "500",
                    "total_price": "5000",
                }
            ],
        },
        "validation_issues": ["Subtotal+Tax-Discount (5900.00) != total_amount (6000.00)"],
    }
    res = client.post("/api/export-csv", json=payload)
    assert res.status_code == 200
    assert "text/csv" in res.headers["content-type"]
    text = res.content.decode("utf-8-sig")
    assert "REVIEW REQUIRED" in text
    assert "INV-5543" in text
    assert "Steel Rods" in text
