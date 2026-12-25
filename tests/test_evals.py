from datetime import date
from decimal import Decimal

from evals import run_evals
from evals.run_evals import _database_cases
from receipts.db import save_receipt
from receipts.qa import GroundedAnswer
from receipts.schema import LineItem, Receipt


def test_database_cases_use_actual_receipt_values():
    receipts = [
        {
            "receipt_id": "1",
            "vendor": "Cafe",
            "total_amount": "12.50",
        },
        {
            "receipt_id": "2",
            "vendor": "Hotel",
            "total_amount": "277.02",
        },
    ]

    cases = _database_cases(receipts)

    assert cases == [
        (
            "What was my largest expense?",
            "Hotel with a total of 277.02",
        ),
        (
            "What was my total spending?",
            str(Decimal("289.52")),
        ),
        (
            "How many receipts do I have?",
            "2",
        ),
    ]


def test_database_evaluator_reads_actual_database(tmp_path, monkeypatch):
    db_path = tmp_path / "receipts.db"
    receipt = Receipt(
        receipt_id="receipt-1",
        vendor="Hotel",
        date=date(2025, 1, 10),
        total_amount=Decimal("277.02"),
        line_items=[
            LineItem(
                description="Room",
                quantity=1,
                total_price=Decimal("277.02"),
            )
        ],
        tax=Decimal("0"),
        tip=Decimal("0"),
        category="travel",
        confidence_score=1.0,
    )
    save_receipt(str(db_path), receipt, "saved")

    monkeypatch.setattr(run_evals, "index_receipt", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        run_evals,
        "answer_question",
        lambda *args, **kwargs: GroundedAnswer(
            answer="ok",
            citations=[],
        ),
    )
    monkeypatch.setattr(
        run_evals,
        "_judge_rag",
        lambda *args, **kwargs: run_evals.RagJudgeResult(
            faithfulness=1.0,
            relevance=1.0,
            reason="ok",
        ),
    )

    metrics = run_evals.evaluate_database(
        db_path,
        client=object(),
        model="test-model",
        embedding_model="test-embedding",
    )

    assert metrics["receipt_count"] == 1
    assert metrics["database_total"] == 277.02
    assert metrics["largest_expense"] == 277.02
    assert metrics["rag_faithfulness"] == 1.0
    assert metrics["rag_relevance"] == 1.0
