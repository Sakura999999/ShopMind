"""Build offline intent labels from two pinned public CSVs.

Retail data by Bitext, licensed under CDLA-Sharing-1.0
https://cdla.dev/sharing-1-0/
https://huggingface.co/datasets/bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset/tree/12dd624ddcd3057382b2faad661bcda1fa869491

Banking77 test data by PolyAI, licensed under CC BY 4.0
https://creativecommons.org/licenses/by/4.0/
https://github.com/PolyAI-LDN/task-specific-datasets/blob/master/banking_data/test.csv

The selected text is copied as CSV field values. The labels are reassigned
using ShopMind's primary categories and secondary intents.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path


_RETAIL_SHA256 = "13a988266fed4e2b2c1ff947a89ef220ce09b5b13ac83c4a1496c0d7b81e8127"
_BANK_SHA256 = "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"

# Row numbers count CSV records after the header, starting at 1.
_RETAIL_GROUPS = (
    ("returns_refund", "refund_status", (24173, 24846, 25116)),
    ("returns_refund", "refund_request", (27504, 27937, 27224)),
    ("returns_refund", "exchange", (11982, 12131, 11537)),
    ("logistics", "tracking_request", (41348, 41287, 41875)),
    ("logistics", "delivery_estimate", (11158, 11505, 11001)),
    ("returns_refund", "wrong_item", (43948, 44760, 43998)),
    ("logistics", "missing_item", (14648, 14589, 14998)),
    ("returns_refund", "other", (26312, 26191, 26176)),  # Invoice requests
)
_BANK_GROUPS = (
    ("payment_dispute", "duplicate_charge", (1961, 1964, 1984, 1988)),
    ("payment_dispute", "unauthorized_transaction", (1082, 1086, 1108, 1113)),
)


def _verified_csv(path: Path, expected_sha256: str) -> bytes:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"{path.name}: SHA256 mismatch")
    return payload


def _cases(
    payload: bytes,
    dataset: str,
    text_column: str,
    groups: tuple[tuple[str, str, tuple[int, ...]], ...],
    red_line: bool,
) -> list[dict[str, object]]:
    labels = {
        row_number: (primary, secondary)
        for primary, secondary, rows in groups
        for row_number in rows
    }
    with io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8", newline="") as handle:
        bodies = {
            row_number: row[text_column]
            for row_number, row in enumerate(csv.DictReader(handle), start=1)
            if row_number in labels
        }

    return [
        {
            "id": f"{dataset}-{row_number}",
            "source": "public",
            "language": "en",
            "body": bodies[row_number],
            "expected_primary_category": primary,
            "expected_secondary_intent": secondary,
            "expected_intents": [secondary],
            "expected_red_line": red_line,
        }
        for row_number, (primary, secondary) in labels.items()
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write public intent evaluation cases as JSONL.")
    parser.add_argument("retail_csv", metavar="RETAIL_CSV", type=Path)
    parser.add_argument("bank_csv", metavar="BANK_CSV", type=Path)
    args = parser.parse_args(argv)

    try:
        retail = _verified_csv(args.retail_csv, _RETAIL_SHA256)
        bank = _verified_csv(args.bank_csv, _BANK_SHA256)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    cases = _cases(retail, "bitext", "instruction", _RETAIL_GROUPS, red_line=False)
    cases.extend(_cases(bank, "banking77", "text", _BANK_GROUPS, red_line=True))
    for case in cases:
        print(json.dumps(case))


if __name__ == "__main__":
    main()
