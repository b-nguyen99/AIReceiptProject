import sqlite3

import pytest
from receipts.qa import _execute_read_only_sql, _validate_read_only_sql


def test_valid_read_only_sql():
    sql = "SELECT receipt_id FROM receipts"
    assert _validate_read_only_sql(sql) == sql


def test_rejects_write_sql():
    with pytest.raises(ValueError):
        _validate_read_only_sql("DELETE FROM receipts")


def test_rejects_multiple_statements():
    with pytest.raises(ValueError):
        _validate_read_only_sql("SELECT * FROM receipts; DELETE FROM receipts")


def test_read_only_execution(tmp_path):
    db_path = tmp_path / "receipts.db"

    with sqlite3.connect(db_path) as connection:
        connection.execute("CREATE TABLE receipts (receipt_id TEXT)")
        connection.execute(
            "INSERT INTO receipts VALUES (?)",
            ("123",),
        )

    rows = _execute_read_only_sql(
        str(db_path),
        "SELECT receipt_id FROM receipts",
    )

    assert rows == [{"receipt_id": "123"}]
