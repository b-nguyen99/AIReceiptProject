# Receipt Organizer

An AI-powered app that turns receipt photos into clean, categorized expense records. A vision model
reads each receipt, guardrails check its work, and anything doubtful pauses for a human to review.
You can then ask questions about your spending and your expense policy, with cited answers.

**Problem:** manually typing receipts into a spreadsheet is slow, and fully automatic OCR silently
gets amounts wrong. This app automates the easy cases and asks you about the risky ones.

## AI features

| Feature | What it does |
|---|---|
| Vision extraction | GPT-4o-mini reads a receipt image into a validated schema (vendor, date, items, tax, tip, total). |
| Guardrails | Input checks (type, size, decodable image) and output checks (math adds up, plausible date, and prompt-injection text). |
| Prompt chaining | Extraction, then categorization, then routing, each a separate model call with a narrow job. |
| RAG | Q&A retrieves policy chunks and receipt history from SQLite embeddings. |
| Human-in-the-loop | Low-confidence or flagged receipts pause the graph. You fix fields next to the original image, then it resumes. |
| LangGraph | The whole workflow is a graph with conditional edges, a checkpointer and an interrupt. |
| Database-backed evals | The live evaluator reads the actual receipt database, copies it to a temporary file, and scores Q&A answers for largest expense, total spending, and receipt count. |

## Architecture

```mermaid
flowchart TD
  A[Upload] --> B[validate_input<br/>input guardrail]
  B -->|bad file| X[Rejected]
  B --> C[extract<br/>vision LLM]
  C --> D[output_guardrails]
  D -->|injection or invalid fields| X
  D --> E[categorize<br/>LLM]
  E --> F{confidence_router}
  F -->|flags or low confidence| G[human_review<br/>graph interrupt]
  F -->|clean| H[save]
  G -->|approve / correct| H
  G -->|discard| Y[Discarded]
  H --> I[(SQLite + embeddings)]
```

The injection and output checks run on the extracted text, because that is the earliest point the
receipt's content is readable. The extraction prompt also tells the model to treat image text as
data, so the defense has two layers.

## Setup

From the project directory:

```powershell
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
pip install openai pydantic python-dotenv pillow numpy streamlit langgraph pytest
```

Set your API key before running the app or live evaluator:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
```

Optional environment variables:

```powershell
$env:OPENAI_MODEL = "gpt-4o-mini"
$env:OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
$env:RECEIPT_DB_PATH = "C:\path\to\receipts.db"
```

Run the app:

```powershell
streamlit run app.py
```

## Tests and evals

Run all offline tests from the project directory:

```powershell
python -m pytest
```

Run only the evaluator tests:

```powershell
python -m pytest tests\test_evals.py
```

Run the live database-backed evaluation:

```powershell
python -m evals.run_evals
```

The live evaluator reads the actual receipt database at `RECEIPT_DB_PATH`, or
`data/receipts.db` when the environment variable is unset. It copies the database
to a temporary file, indexes the stored receipts, and asks Q&A questions for the
largest expense, total spending, and receipt count. It uses live OpenAI API calls
and writes `evals/results.md`.

The evaluator reports:

- Receipt count
- Database total
- Largest expense
- LLM-judged faithfulness
- LLM-judged relevance

The evaluator requires a database containing at least one receipt. It does not
re-run vision extraction or guardrails because receipt images are not stored.

The synthetic receipt generator remains available for development:

```powershell
python -m evals.make_synthetic
```

It generates 25 labeled receipt images under `evals/data/`.

## Project structure

```
app.py                  Streamlit UI (upload, review, history, and Q&A)
receipts/graph.py       LangGraph workflow
receipts/guardrails.py  Input and output checks
receipts/extract.py     Vision extraction (structured output)
receipts/categorize.py  Categorization with RAG
receipts/rag.py         Embeddings + cosine search over SQLite
receipts/qa.py          Plan -> SQL + retrieval -> grounded answer
receipts/db.py          SQLite storage
evals/run_evals.py      Live database-backed evaluator
evals/make_synthetic.py Optional synthetic receipt generator
tests/test_qa.py        SQL validation and numeric-cast tests
tests/test_evals.py     Database-backed evaluator tests
pytest.ini              Makes the project root importable by pytest
```

## Limitations

- **Database-backed eval scope.** The live evaluator checks stored receipt data and Q&A answers.
  It cannot re-run vision extraction or guardrails because receipt images are not stored.
- **Numeric storage.** Receipt amounts are stored as exact decimal strings in SQLite text columns.
  Numeric SQL queries cast `total_amount` to `REAL`; the evaluator uses Python `Decimal` for exact
  database totals and largest-expense calculations.
- **Database size.** The evaluator reads at most 1,000 receipts.
- **Prompt-injection defense is not complete.** The regex patterns catch common phrasing, not clever
  rewording. The human review step is the backstop.
- **LLM-as-judge is imperfect.** The judge model can be wrong or biased toward fluent answers.
- **Single user, no login.** Data lives in a local SQLite file. Receipt images are not stored, only
  the extracted fields. Images are sent to OpenAI for processing.
- **Vector search is a brute-force numpy scan.** Fine for thousands of receipts, not millions.
- **Currency.** Amounts are stored as printed, with no conversion.
- **Review state is in memory.** A paused review is lost if you restart the app (swap `MemorySaver`
  for a SQLite checkpointer to persist it).
- **Windows cleanup.** SQLite connections are explicitly closed so temporary evaluation databases
  can be removed on Windows.
- Not tax or accounting advice.
