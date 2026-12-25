import os

from dotenv import load_dotenv
from openai import OpenAI

from .schema import CategoryDecision, Receipt

load_dotenv()


def create_openai_categorizer(
    model: str = "gpt-4o-mini",
):
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def categorize_receipt(receipt: Receipt) -> Receipt:
        text = " ".join(
            f"- {item.description}: {item.total_price}" for item in receipt.line_items
        )

        response = client.chat.completions.parse(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Categorize the receipt using only the allowed "
                        "categories: restaurant, travel, office, groceries, "
                        "or other. Use vendor and item descriptions. "
                        "Return a confidence score from 0 to 1."
                    ),
                },
                {
                    "role": "user",
                    "content": (f"Vendor: {receipt.vendor}\nItems:\n{text}"),
                },
            ],
            response_format=CategoryDecision,
        )

        decision = response.choices[0].message.parsed
        if decision is None:
            raise RuntimeError("Categorization returned no valid result")

        return receipt.model_copy(
            update={
                "category": decision.category,
                "confidence_score": decision.confidence_score,
            }
        )

    return categorize_receipt
