from collections.abc import Callable
from typing import TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .db import save_receipt
from .guardrails import (
    GuardrailResult,
    validate_input,
    validate_receipt_data,
)
from .schema import Receipt, ReviewDecision


class ReceiptState(TypedDict, total=False):
    receipt_id: str
    image_bytes: bytes
    mime_type: str
    db_path: str
    receipt: Receipt
    input_guardrail: GuardrailResult
    output_guardrail: GuardrailResult
    route: str
    status: str
    error: str


Extractor = Callable[[bytes, str, str], Receipt]
Categorizer = Callable[[Receipt], Receipt]


def build_workflow(
    extractor: Extractor,
    categorizer: Categorizer,
):
    graph = StateGraph(ReceiptState)

    def validate(state: ReceiptState) -> ReceiptState:
        result = validate_input(
            state["image_bytes"],
            state["mime_type"],
        )

        return {
            "input_guardrail": result,
            "status": result.status,
        }

    def extract(state: ReceiptState) -> ReceiptState:
        try:
            receipt = extractor(
                state["image_bytes"],
                state["mime_type"],
                state["receipt_id"],
            )
            return {"receipt": receipt}
        except (RuntimeError, TypeError, ValueError) as exc:
            return {
                "error": str(exc),
                "status": "error",
            }

    def output_guardrail(state: ReceiptState) -> ReceiptState:
        result = validate_receipt_data(state["receipt"])

        return {
            "output_guardrail": result,
            "status": result.status,
        }

    def categorize(state: ReceiptState) -> ReceiptState:
        return {
            "receipt": categorizer(state["receipt"]),
        }

    def route(state: ReceiptState) -> ReceiptState:
        guardrail = state["output_guardrail"]

        if guardrail.status == "fail":
            return {"route": "end"}

        if guardrail.status == "review":
            return {"route": "human_review"}

        confidence = state["receipt"].confidence_score or 0
        if confidence < 0.7:
            return {"route": "human_review"}

        return {"route": "save"}

    def human_review(state: ReceiptState) -> ReceiptState:
        decision = ReviewDecision.model_validate(
            interrupt(
                {
                    "receipt_id": state["receipt_id"],
                    "receipt": state["receipt"].model_dump(mode="json"),
                    "reasons": state["output_guardrail"].reason,
                }
            )
        )

        if decision.approved:
            return {
                "status": "approved",
                "route": "save",
            }

        return {
            "status": "discarded",
            "route": "end",
        }

    def save(state: ReceiptState) -> ReceiptState:
        status = "approved" if state.get("status") == "approved" else "saved"

        save_receipt(
            state["db_path"],
            state["receipt"],
            status,
        )

        return {"status": status}

    graph.add_node("validate", validate)
    graph.add_node("extract", extract)
    graph.add_node("output_guardrail", output_guardrail)
    graph.add_node("categorize", categorize)
    graph.add_node("route", route)
    graph.add_node("human_review", human_review)
    graph.add_node("save", save)
    graph.add_edge(START, "validate")

    graph.add_conditional_edges(
        "validate",
        lambda state: "extract" if state.get("status") != "fail" else "end",
        {"extract": "extract", "end": END},
    )

    graph.add_conditional_edges(
        "extract",
        lambda state: "output_guardrail" if state.get("status") != "error" else "end",
        {"output_guardrail": "output_guardrail", "end": END},
    )

    graph.add_edge("output_guardrail", "categorize")
    graph.add_edge("categorize", "route")

    graph.add_conditional_edges(
        "route",
        lambda state: state["route"],
        {
            "human_review": "human_review",
            "save": "save",
            "end": END,
        },
    )

    graph.add_conditional_edges(
        "human_review",
        lambda state: state["route"],
        {"save": "save", "end": END},
    )

    graph.add_edge("save", END)

    return graph.compile(checkpointer=MemorySaver())


def initial_state(
    image_bytes: bytes,
    mime_type: str,
    db_path: str,
) -> ReceiptState:
    return {
        "receipt_id": str(uuid4()),
        "image_bytes": image_bytes,
        "mime_type": mime_type,
        "db_path": db_path,
    }
