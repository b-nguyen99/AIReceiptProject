from datetime import date
from decimal import Decimal
from io import BytesIO
from typing import Literal

from PIL import Image
from pydantic import BaseModel, Field

from .schema import Receipt

GuardrailStatus = Literal["pass", "fail", "review"]


class GuardrailResult(BaseModel):
    status: GuardrailStatus = Field(description="Result of the guardrail check")
    reason: list[str] = Field(description="Reason for the guardrail result")
    # receipt_id: str = Field(description="Unique identifier for the receipt associated with this guardrail result")


INJECTION_PATTERNS = (
    "ignore previous",
    "disregard previous",
    "system prompt",
    "jailbreak",
    "developer message",
)


def validate_input(
    image_bytes: bytes,
    mime_type: str,
    max_bytes: int = 10 * 1024 * 1024,  # 10 MB
) -> GuardrailResult:
    if mime_type not in {"image/jpeg", "image/png", "image/tiff", "image/webp"}:
        return GuardrailResult(
            status="fail",
            reason=[
                f"Unsupported MIME type: {mime_type}. Supported types are JPEG, PNG, TIFF, and WebP."
            ],
        )

    if not image_bytes:
        return GuardrailResult(
            status="fail",
            reason=["No image data provided."],
        )

    if len(image_bytes) > max_bytes:
        return GuardrailResult(
            status="fail",
            reason=[
                f"Image size exceeds the maximum allowed size of {max_bytes} bytes."
            ],
        )

    try:
        with Image.open(BytesIO(image_bytes)) as img:
            img.verify()
    except (OSError, SyntaxError):
        return GuardrailResult(
            status="reject",
            reason=["Image is not decodable"],
        )

    return GuardrailResult(status="pass", reason=["Input validation passed"])


def validate_receipt_data(receipt: Receipt) -> GuardrailResult:
    reasons = []

    if not receipt.receipt_id:
        reasons.append("Receipt ID is missing.")

    if not receipt.vendor:
        reasons.append("Vendor name is missing.")

    text = " ".join([item.description for item in receipt.line_items]).lower()

    if any(pattern in text for pattern in INJECTION_PATTERNS):
        reasons.append("Potential prompt injection detected in line item descriptions.")

    if receipt.date > date.today():
        reasons.append("Receipt date is in the future.")

    if receipt.date.year < 2000:
        reasons.append("Receipt date is too far in the past.")

    line_item_sum = Decimal("0.00")

    for item in receipt.line_items:
        if not item.description:
            reasons.append("Line item description is missing.")

        expected_total = item.quantity * item.unit_price
        if item.total_price != expected_total:
            reasons.append(
                f"Line item '{item.description}' total price ({item.total_price}) does not match quantity ({item.quantity}) * unit price ({item.unit_price})."
            )

        line_item_sum += item.total_price

    calculated_total = line_item_sum + receipt.tax + receipt.tip

    if calculated_total != receipt.total_amount:
        reasons.append(
            f"Total amount ({receipt.total_amount}) does not match the sum of line items ({line_item_sum}) + tax ({receipt.tax}) + tip ({receipt.tip})."
        )

    if "Potential prompt injection detected in line item descriptions." in reasons:
        return GuardrailResult(status="fail", reason=reasons)

    if reasons:
        return GuardrailResult(status="review", reason=reasons)

    return GuardrailResult(status="pass", reason=reasons)
