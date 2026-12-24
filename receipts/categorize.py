from .schema import Receipt

CATEGORY_RULES = (
    ("meals", ("restaurant", "cafe", "coffee", "pizza", "burger")),
    ("travel", ("hotel", "airline", "uber", "taxi", "rideshare")),
    ("office", ("office", "printer", "paper", "software")),
    ("groceries", ("grocery", "market", "supermarket")),
)


def categorize_receipt(receipt: Receipt) -> Receipt:
    text = " ".join(
        [receipt.vendor, *(item.description for item in receipt.line_items)]
    ).lower()

    for category, keywords in CATEGORY_RULES:
        if any(keyword in text for keyword in keywords):
            return receipt.model_copy(
                update={
                    "category": category,
                    "confidence_score": 0.8,  # Assuming high confidence if a category is matched
                }
            )

    return receipt.model_copy(
        update={
            "category": "other",
            "confidence_score": 0.4,
        }
    )
