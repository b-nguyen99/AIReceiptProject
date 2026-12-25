import json
import os
import shutil
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from openai import OpenAI
from pydantic import BaseModel, Field
from receipts.db import list_receipts
from receipts.qa import answer_question
from receipts.rag import index_receipt
from receipts.schema import LineItem, Receipt


class RagJudgeResult(BaseModel):
    faithfulness: float = Field(ge=0, le=1)
    relevance: float = Field(ge=0, le=1)
    reason: str


def _database_cases(receipts: list[dict]) -> list[tuple[str, str]]:
    if not receipts:
        raise ValueError("Receipt database contains no receipts")

    parsed = [
        (
            receipt,
            Decimal(receipt["total_amount"]),
        )
        for receipt in receipts
    ]
    largest_receipt, largest_amount = max(
        parsed,
        key=lambda item: item[1],
    )
    total_amount = sum(amount for _, amount in parsed)

    return [
        (
            "What was my largest expense?",
            f"{largest_receipt['vendor']} with a total of {largest_amount}",
        ),
        (
            "What was my total spending?",
            str(total_amount),
        ),
        (
            "How many receipts do I have?",
            str(len(receipts)),
        ),
    ]


def _receipt_from_row(row: dict) -> Receipt:
    return Receipt(
        receipt_id=row["receipt_id"],
        vendor=row["vendor"],
        date=date.fromisoformat(row["receipt_date"]),
        total_amount=Decimal(row["total_amount"]),
        line_items=[
            LineItem.model_validate(item)
            for item in json.loads(row["line_items_json"])
        ],
        tax=Decimal(row["tax"]),
        tip=Decimal(row["tip"]),
        category=row["category"],
        confidence_score=row["confidence_score"],
    )


def _judge_rag(
    client: OpenAI,
    model: str,
    question: str,
    answer: str,
    expected_answer: str,
) -> RagJudgeResult:
    response = client.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Score the answer from 0 to 1 for faithfulness and relevance. "
                    "Faithfulness means it is supported by the expected facts. "
                    "Relevance means it directly answers the question."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n"
                    f"Expected facts: {expected_answer}\n"
                    f"Answer: {answer}"
                ),
            },
        ],
        response_format=RagJudgeResult,
    )
    parsed = response.choices[0].message.parsed
    if parsed is None:
        raise RuntimeError("RAG judge returned no valid result")
    return parsed


def evaluate_database(
    db_path: Path,
    client: OpenAI,
    model: str,
    embedding_model: str,
) -> dict:
    if not db_path.exists():
        raise FileNotFoundError(f"Receipt database not found: {db_path}")

    receipts = list_receipts(str(db_path), limit=1000)
    cases = _database_cases(receipts)

    with TemporaryDirectory() as temp_dir:
        eval_db_path = Path(temp_dir) / "receipts.db"
        shutil.copy2(db_path, eval_db_path)

        for row in receipts:
            receipt = _receipt_from_row(row)
            index_receipt(
                str(eval_db_path),
                receipt,
                client=client,
                model=embedding_model,
            )

        scores = []
        for question, expected_answer in cases:
            answer = answer_question(
                db_path=str(eval_db_path),
                question=question,
                client=client,
                model=model,
                embedding_model=embedding_model,
            )
            scores.append(
                _judge_rag(
                    client,
                    model,
                    question,
                    answer.answer,
                    expected_answer,
                )
            )

    largest_amount = max(Decimal(row["total_amount"]) for row in receipts)
    total_amount = sum(
        Decimal(row["total_amount"]) for row in receipts
    )
    return {
        "receipt_count": len(receipts),
        "database_total": float(total_amount),
        "largest_expense": float(largest_amount),
        "rag_faithfulness": sum(score.faithfulness for score in scores) / len(scores),
        "rag_relevance": sum(score.relevance for score in scores) / len(scores),
    }


def run_evals(db_path: Path, output_path: Path) -> dict:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for live evaluations")

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    embedding_model = os.getenv(
        "OPENAI_EMBEDDING_MODEL",
        "text-embedding-3-small",
    )
    client = OpenAI(api_key=api_key)

    metrics = evaluate_database(
        db_path,
        client,
        model,
        embedding_model,
    )

    rows = "\n".join(
        f"| {name} | {value:.3f} |"
        for name, value in metrics.items()
    )
    output_path.write_text(
        "# Evaluation results\n\n"
        "| Metric | Score |\n"
        "|---|---:|\n"
        f"{rows}\n",
        encoding="utf-8",
    )
    return metrics


def main() -> None:
    project_dir = Path(__file__).parent
    db_path = Path(
        os.getenv("RECEIPT_DB_PATH", project_dir.parent / "data" / "receipts.db")
    )
    metrics = run_evals(
        db_path,
        project_dir / "results.md",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
