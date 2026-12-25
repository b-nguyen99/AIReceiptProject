import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

from .rag import RagResult, retrieve

load_dotenv()

class QueryPlan(BaseModel):
    intent: Literal["spending", "policy", "both"]
    sql: str | None = None
    retrieval_query: str


class GroundedAnswer(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)


FORBIDDEN_SQL_PATTERNS = (
    r"\bINSERT\b",
    r"\bUPDATE\b",
    r"\bDELETE\b",
    r"\bREPLACE\b",
    r"\bCREATE\b",
    r"\bALTER\b",
    r"\bDROP\b",
    r"\bTRUNCATE\b",
    r"\bATTACH\b",
    r"\bDETACH\b",
    r"\bPRAGMA\b",
    r"\bVACUUM\b",
    r"\bREINDEX\b",
    r"\bANALYZE\b",
)


def _validate_read_only_sql(sql: str) -> str:
    query = sql.strip()
    if not query:
        raise ValueError("SQL query is empty")

    if query.endswith(";"):
        query = query[:-1].rstrip()

    if ";" in query:
        raise ValueError("Only one SQL statement is allowed")

    if re.search(r"--|/\*", query):
        raise ValueError("SQL comments are not allowed")

    if not re.match(r"^\s*(SELECT|WITH)\b", query, flags=re.IGNORECASE):
        raise ValueError("Only SELECT or WITH queries are allowed")

    if any(re.search(pattern, query, flags=re.IGNORECASE) for pattern in FORBIDDEN_SQL_PATTERNS):
        raise ValueError("SQL query contains a forbidden operation")

    if not re.search(
        r"\b(?:FROM|JOIN)\s+receipts\b",
        query,
        flags=re.IGNORECASE,
    ):
        raise ValueError("SQL query must read from the receipts table")

    return query


def _execute_read_only_sql(db_path: str, sql: str) -> list[dict]:
    query = _validate_read_only_sql(sql)
    database_uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"

    with closing(sqlite3.connect(database_uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(query).fetchall()

    return [dict(row) for row in rows]


def _build_plan(
    question: str,
    client: OpenAI,
    model: str,
) -> QueryPlan:
    response = client.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Plan how to answer a receipt question. "
                    "Use 'spending' for receipt-history calculations, "
                    "'policy' for expense-policy rules, and 'both' when "
                    "both sources are needed. Generate only read-only "
                    "SELECT or WITH SQL against the receipts table. "
                    "The total_amount column is stored as TEXT. Always "
                    "use CAST(total_amount AS REAL) for numeric comparisons, "
                    "ordering, sums, averages, or extrema. "
                    "Never modify data."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Receipt table columns: receipt_id, vendor, "
                    "receipt_date, total_amount, line_items_json, tax, "
                    "tip, category, confidence_score, status, created_at.\n"
                    "Question: "
                    f"{question}"
                ),
            },
        ],
        response_format=QueryPlan,
    )

    plan = response.choices[0].message.parsed
    if plan is None:
        raise RuntimeError("The model did not return a valid query plan")

    return plan


def _format_retrieval(results: list[RagResult]) -> str:
    if not results:
        return "No relevant retrieval results."

    return "\n\n".join(
        (
            f"[{result.source_type}:{result.source_id}] "
            f"(score={result.score:.3f})\n{result.text}"
        )
        for result in results
    )


def answer_question(
    db_path: str,
    question: str,
    client: OpenAI | None = None,
    model: str | None = None,
    embedding_model: str = "text-embedding-3-small",
) -> GroundedAnswer:
    qa_client = client or OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    selected_model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    plan = _build_plan(question, qa_client, selected_model)

    sql_rows: list[dict] = []
    if plan.intent in {"spending", "both"}:
        if not plan.sql:
            raise ValueError("A spending query requires SQL")
        sql_rows = _execute_read_only_sql(db_path, plan.sql)

    retrieval_results: list[RagResult] = []
    if plan.intent in {"policy", "both"}:
        retrieval_results.extend(
            retrieve(
                db_path=db_path,
                query=plan.retrieval_query,
                source_type="policy",
                limit=5,
                client=qa_client,
                model=embedding_model,
            )
        )

    if plan.intent in {"spending", "both"}:
        retrieval_results.extend(
            retrieve(
                db_path=db_path,
                query=plan.retrieval_query,
                source_type="receipt",
                limit=5,
                client=qa_client,
                model=embedding_model,
            )
        )

    allowed_citations = {
        result.source_id
        for result in retrieval_results
    }
    allowed_citations.update(
        str(row["receipt_id"])
        for row in sql_rows
        if "receipt_id" in row
    )

    response = qa_client.chat.completions.parse(
        model=selected_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the user's question using only the supplied "
                    "SQL rows and retrieved context. If the evidence is "
                    "insufficient, say so. Use only the supplied citation "
                    "IDs. Never invent receipt IDs or policy source IDs."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"SQL query: {plan.sql or 'Not used'}\n"
                    f"SQL rows:\n{json.dumps(sql_rows, ensure_ascii=False)}\n\n"
                    "Retrieved context:\n"
                    f"{_format_retrieval(retrieval_results)}\n\n"
                    "Allowed citation IDs:\n"
                    f"{json.dumps(sorted(allowed_citations))}"
                ),
            },
        ],
        response_format=GroundedAnswer,
    )

    answer = response.choices[0].message.parsed
    if answer is None:
        raise RuntimeError("The model did not return a valid grounded answer")

    invalid_citations = set(answer.citations) - allowed_citations
    if invalid_citations:
        raise RuntimeError(
            "The model returned citations that were not in the evidence"
        )

    return answer
