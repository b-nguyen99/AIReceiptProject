import os
from pathlib import Path

import streamlit as st
from langgraph.types import Command
from receipts.categorize import create_openai_categorizer
from receipts.db import list_receipts
from receipts.extract import create_openai_extractor
from receipts.graph import build_workflow, initial_state
from receipts.qa import answer_question

st.set_page_config(
    page_title="Receipt Organizer",
    layout="wide",
)

st.title("Receipt Organizer")

db_path = os.getenv("RECEIPT_DB_PATH", "data/receipts.db")

Path(db_path).parent.mkdir(parents=True, exist_ok=True)

uploaded_file = st.file_uploader(
    "Upload a receipt",
    type=["jpg", "jpeg", "png", "webp"],
)

process_receipt = False

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()

    st.image(
        image_bytes,
        caption="Uploaded receipt",
        width=500,
    )

    process_receipt = st.button(
        "Process receipt",
        type="primary",
    )

result = st.session_state.get("workflow_result")

if "workflow" not in st.session_state:
    extractor = create_openai_extractor()
    st.session_state["workflow"] = build_workflow(
        extractor=extractor,
        categorizer=create_openai_categorizer(),
    )

if process_receipt:

    state = initial_state(
            image_bytes=image_bytes,
            mime_type=uploaded_file.type,
            db_path=db_path,
        )
    
    config = {
        "configurable": {
            "thread_id": state["receipt_id"],
        }
    }

    with st.spinner("Processing receipt..."):
        result = st.session_state["workflow"].invoke(state, config=config)
    

    st.session_state["receipt_id"] = state["receipt_id"]
    st.session_state["workflow_config"] = config
    st.session_state["workflow_result"] = result


def display_result(result: dict) -> None:
    visible_result = {
        key: value
        for key, value in result.items()
        if key != "image_bytes"
    }
    st.write(visible_result)

if result is not None:
    display_result(result)

    interrupts = result.get("__interrupt__", [])

    if interrupts:
        interrupt_payload = interrupts[0].value

        st.warning("This receipt requires human review.")
        st.json(interrupt_payload)

        approved = st.button("Approve receipt")
        discarded = st.button("Discard receipt")

        if approved or discarded:
            decision = {
                "receipt_id": interrupt_payload["receipt_id"],
                "approved": approved,
                "reviewer_comments": None,
            }

            resumed = st.session_state["workflow"].invoke(
                Command(resume=decision),
                config=st.session_state["workflow_config"],
            )

            st.session_state["workflow_result"] = resumed
            display_result(resumed)


st.divider()
st.header("Receipt history")

receipts = list_receipts(db_path)

if receipts:
    st.dataframe(receipts, width="stretch")
else:
    st.info("No receipts have been saved yet.")

st.header("Ask about your receipts")

question = st.text_input("Question")

if st.button("Ask") and question.strip():
    with st.spinner("Answering..."):
        answer = answer_question(
            db_path=db_path,
            question=question,
        )

    st.write(answer.answer)
    st.write("Citations:", answer.citations)


