import json
import os
from pathlib import Path

from receipts.db import list_receipts


def export_corrections(
    db_path: str | None = None,
    output_path: str | None = None,
) -> Path:
    selected_db = Path(
        db_path or os.getenv("RECEIPT_DB_PATH", "data/receipts.db")
    )
    selected_output = Path(
        output_path or Path(__file__).parent / "data" / "corrections.json"
    )

    if not selected_db.exists():
        raise FileNotFoundError(f"Receipt database not found: {selected_db}")

    cases = []
    for receipt in list_receipts(str(selected_db), limit=1000):
        cases.append(
            {
                "id": receipt["receipt_id"],
                "file": None,
                "kind": "correction",
                "expected_extract": True,
                "expected_guardrail": "pass",
                "expected": {
                    "vendor": receipt["vendor"],
                    "date": receipt["receipt_date"],
                    "total_amount": receipt["total_amount"],
                    "tax": receipt["tax"],
                    "category": receipt["category"],
                },
            }
        )

    selected_output.parent.mkdir(parents=True, exist_ok=True)
    selected_output.write_text(
        json.dumps(
            {"schema_version": 1, "cases": cases},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return selected_output


def main() -> None:
    output_path = export_corrections()
    print(f"Exported corrections to {output_path}")


if __name__ == "__main__":
    main()
