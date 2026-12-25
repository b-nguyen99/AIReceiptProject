import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest
from receipts.qa import (
    QueryPlan,
    _build_plan,
    _execute_read_only_sql,
    _validate_read_only_sql,
)


def test_valid_read_only_sql():
    sql = "SELECT receipt_id FROM receipts"
    assert _validate_read_only_sql(sql) == sql


def test_allows_one_trailing_semicolon():
    sql = "SELECT receipt_id FROM receipts;"
    assert _validate_read_only_sql(sql) == sql[:-1]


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


def test_read_only_execution_closes_connection(tmp_path, monkeypatch):
    db_path = tmp_path / "receipts.db"
    connections = []
    real_connect = sqlite3.connect

    def tracking_connect(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", tracking_connect)

    with closing(real_connect(db_path)) as connection:
        connection.execute("CREATE TABLE receipts (receipt_id TEXT)")

    _execute_read_only_sql(
        str(db_path),
        "SELECT receipt_id FROM receipts",
    )

    with pytest.raises(sqlite3.ProgrammingError):
        connections[0].execute("SELECT 1")


def test_plan_prompt_requires_numeric_total_cast():
    captured = {}

    def parse(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        parsed=QueryPlan(
                            intent="spending",
                            sql="SELECT receipt_id FROM receipts",
                            retrieval_query="largest expense",
                        )
                    )
                )
            ]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(parse=parse),
        )
    )

    _build_plan("What was my largest expense?", client, "test-model")

    prompt = "\n".join(
        message["content"] for message in captured["messages"]
    )
    assert "CAST(total_amount AS REAL)" in prompt
