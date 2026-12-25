from datetime import date
from decimal import Decimal
from typing import Literal, Optional

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    description: str = Field(description="Description of the line item")
    quantity: int = Field(
        gt=0,
        description="Quantity of the item",
    )
    total_price: Decimal = Field(
        gt=0,
        description="Total price for the line item",
    )
    # unit_price: Decimal = Field(
    #     total_price / quantity, gt=0, description="Unit price of the item"
    # )


class Receipt(BaseModel):
    receipt_id: str = Field(description="Unique identifier for the receipt")
    date: date
    vendor: str = Field(description="Vendor name")
    total_amount: Decimal = Field(gt=0, description="Total amount of the receipt")
    line_items: list[LineItem] = Field(
        min_length=1, description="List of line items in the receipt"
    )
    tax: Decimal = Field(
        default=Decimal("0.00"), ge=0, description="Tax amount for the receipt"
    )
    tip: Decimal = Field(
        default=Decimal("0.00"), ge=0, description="Tip amount for the receipt"
    )
    category: Optional[str] = Field(  # noqa: UP045
        default=None,
        description="Category of the receipt (e.g., groceries, dining, etc.)",
    )
    confidence_score: Optional[float] = Field(  # noqa: UP045
        default=0.0,
        ge=0,
        le=1,
        description="Confidence score of the receipt data extraction (0 to 1)",
    )


class ReviewDecision(BaseModel):
    receipt_id: str = Field(description="Unique identifier for the receipt")
    approved: bool = Field(description="Whether the receipt is approved or not")
    reviewer_comments: Optional[str] = Field(  # noqa: UP045
        default=None, description="Comments from the reviewer regarding the decision"
    )


class CategoryDecision(BaseModel):
    category: Literal[
        "restaurant",
        "travel",
        "office",
        "groceries",
        "other",
    ] = Field(description="Category assigned to the receipt")
    confidence_score: float = Field(ge=0, le=1, description="Confidence score of the categorization (0 to 1)")
