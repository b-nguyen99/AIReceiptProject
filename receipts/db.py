import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .schema import Receipt


def init_db(db_path: str) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS receipts (
                receipt_id TEXT PRIMARY KEY,
                vendor TEXT NOT NULL,
                receipt_date TEXT NOT NULL,
                total_amount TEXT NOT NULL,
                line_items_json TEXT NOT NULL,
                tax TEXT NOT NULL,
                tip TEXT NOT NULL,
                category TEXT,
                confidence_score REAL NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )


def save_receipt(db_path: str, receipt: Receipt, status: str) -> None:
    init_db(db_path)

    line_items_json = json.dumps(
        [item.model_dump(mode="json") for item in receipt.line_items],
        ensure_ascii=True,
    )

    with closing(sqlite3.connect(db_path)) as connection:
        with connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO receipts (
                    receipt_id,
                    vendor,
                    receipt_date,
                    total_amount,
                    line_items_json,
                    tax,
                    tip,
                    category,
                    confidence_score,
                    status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt.receipt_id,
                    receipt.vendor,
                    receipt.date.isoformat(),
                    str(receipt.total_amount),
                    line_items_json,
                    str(receipt.tax),
                    str(receipt.tip),
                    receipt.category,
                    receipt.confidence_score,
                    status,
                ),
            )


def list_receipts(db_path: str, limit: int = 50) -> list[dict]:
    init_db(db_path)

    with closing(sqlite3.connect(db_path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT *
            FROM receipts
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [dict(row) for row in rows]
