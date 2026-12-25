import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

from .schema import Receipt

load_dotenv()


class RagResult(BaseModel):
    source_type: Literal["policy", "receipt"] = Field(
        description="Type of the source document"
    )
    source_id: str = Field(description="Unique identifier for the source document")
    text: str = Field(description="Text content of the source document")
    score: float = Field(
        ge=0, le=1, description="Relevance score of the source document to the query"
    )


def init_rag_db(db_path: str) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(db_path)) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS rag_chunks (
                chunk_id TEXT PRIMARY KEY,
                source_type TEXT NOT NULL
                    CHECK (source_type IN ('policy', 'receipt')),
                source_id TEXT NOT NULL,
                text TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE INDEX IF NOT EXISTS idx_rag_chunks_source
            ON rag_chunks(source_type, source_id);
            """
        )


def embed_text(
    text: str, client: OpenAI | None = None, model: str = "text-embedding-3-small"
) -> np.ndarray:
    embedding_client = client or OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    embedding_model = model

    response = embedding_client.embeddings.create(
        input=text,
        model=embedding_model,
    )

    vector = np.asarray(response.data[0].embedding, dtype=np.float32)

    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("Embedding vector cannot be zero")

    return vector / norm


def chunk_policy_text(text: str) -> list[str]:
    chunks = [block.strip() for block in text.split("\n\n") if block.strip()]

    if not chunks:
        raise ValueError("Expense policy is empty")

    return chunks


def index_policy(
    db_path: str,
    policy_path: str,
    client: OpenAI | None = None,
    model: str = "text-embedding-3-small",
) -> int:
    init_rag_db(db_path)

    policy_text = Path(policy_path).read_text(encoding="utf-8")
    chunks = chunk_policy_text(policy_text)

    embedding_client = client or OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    with closing(sqlite3.connect(db_path)) as connection:
        with connection:
            connection.execute("DELETE FROM rag_chunks WHERE source_type = 'policy'")

            for index, chunk in enumerate(chunks):
                vector = embed_text(
                    chunk,
                    client=embedding_client,
                    model=model,
                )

                connection.execute(
                    """
                    INSERT INTO rag_chunks (
                        chunk_id,
                        source_type,
                        source_id,
                        text,
                        embedding_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        f"policy:{index}",
                        "policy",
                        f"expense_policy:{index}",
                        chunk,
                        json.dumps(vector.tolist()),
                    ),
                )

    return len(chunks)


def index_receipt(
    db_path: str,
    receipt: Receipt,
    client: OpenAI | None = None,
    model: str = "text-embedding-3-small",
) -> None:
    init_rag_db(db_path)

    receipt_text = json.dumps(
        receipt.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
    )

    embedding_client = client or OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    vector = embed_text(
        receipt_text,
        client=embedding_client,
        model=model,
    )

    with closing(sqlite3.connect(db_path)) as connection:
        with connection:
            connection.execute(
                """
                DELETE FROM rag_chunks
                WHERE source_type = 'receipt'
                  AND source_id = ?
                """,
                (receipt.receipt_id,),
            )

            connection.execute(
                """
                INSERT INTO rag_chunks (
                    chunk_id,
                    source_type,
                    source_id,
                    text,
                    embedding_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    f"receipt:{receipt.receipt_id}",
                    "receipt",
                    receipt.receipt_id,
                    receipt_text,
                    json.dumps(vector.tolist()),
                ),
            )


def retrieve(
    db_path: str,
    query: str,
    source_type: Literal["policy", "receipt"] | None = None,
    limit: int = 5,
    client: OpenAI | None = None,
    model: str = "text-embedding-3-small",
) -> list[RagResult]:
    init_rag_db(db_path)

    embedding_client = client or OpenAI(
        api_key=os.getenv("OPENAI_API_KEY")
    )
    query_vector = embed_text(
        query,
        client=embedding_client,
        model=model,
    )

    with closing(sqlite3.connect(db_path)) as connection:
        connection.row_factory = sqlite3.Row

        if source_type is None:
            rows = connection.execute(
                """
                SELECT source_type, source_id, text, embedding_json
                FROM rag_chunks
                """
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT source_type, source_id, text, embedding_json
                FROM rag_chunks
                WHERE source_type = ?
                """,
                (source_type,),
            ).fetchall()

    results: list[RagResult] = []

    for row in rows:
        chunk_vector = np.asarray(
            json.loads(row["embedding_json"]),
            dtype=np.float32,
        )
        score = float(np.dot(query_vector, chunk_vector))

        results.append(
            RagResult(
                source_type=row["source_type"],
                source_id=row["source_id"],
                text=row["text"],
                score=max(0.0, min(1.0, score)),
            )
        )

    results.sort(key=lambda result: result.score, reverse=True)
    return results[:limit]
