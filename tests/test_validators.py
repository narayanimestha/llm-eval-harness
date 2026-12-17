import pytest
from decimal import Decimal
from app.schemas import InvoiceExtraction, LineItem

def test_valid_invoice_extraction():
    data = {
        "invoice_number": "INV-100",
        "invoice_date": "2026-01-15",
        "vendor_name": "Test Vendor",
        "vendor_gstin": "29AABCA1234F1Z5",
        "buyer_name": "Test Buyer",
        "buyer_gstin": "07AAACG9876K1ZU",
        "currency": "INR",
        "line_items": [
            {
                "description": "Item A",
                "quantity": 2,
                "unit_price": 500,
                "total_price": 1000
            }
        ],
        "subtotal": 1000,
        "cgst_amount": 90,
        "sgst_amount": 90,
        "igst_amount": 0,
        "tax_amount": 180,
        "total_amount": 1180
    }
    invoice = InvoiceExtraction.model_validate(data)
    assert invoice.invoice_number == "INV-100"
    assert invoice.subtotal == Decimal("1000")
    assert invoice.total_amount == Decimal("1180")
    assert invoice.vendor_gstin == "29AABCA1234F1Z5"

def test_gstin_cleaning_and_nullification():
    data = {
        "invoice_number": "INV-101",
        "vendor_name": "No GST Vendor",
        "vendor_gstin": "   ",
        "buyer_gstin": "NULL",
        "subtotal": 500,
        "total_amount": 500
    }
    invoice = InvoiceExtraction.model_validate(data)
    assert invoice.vendor_gstin is None
    assert invoice.buyer_gstin is None

def test_negative_amount_validation():
    data = {
        "invoice_number": "INV-NEG",
        "subtotal": -100,
        "total_amount": -100
    }
    with pytest.raises(Exception):
        InvoiceExtraction.model_validate(data)

def test_currency_literal_validation():
    data = {
        "invoice_number": "INV-CURR",
        "currency": "INVALID_CURR",
        "subtotal": 100,
        "total_amount": 100
    }
    with pytest.raises(Exception):
        InvoiceExtraction.model_validate(data)
