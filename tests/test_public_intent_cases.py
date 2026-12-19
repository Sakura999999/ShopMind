import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from evaluation import public_intent_cases


def _mock_csv_files(monkeypatch):
    retail = b'instruction,response\n"A multiline\nrequest",ignored\nA follow-up,ignored\n'
    bank = b'text,category\n"A second charge, please check",ignored\n'
    files = {}
    for filename, payload in (("retail.csv", retail), ("bank.csv", bank)):
        path = Mock(spec=Path)
        path.name = filename
        path.read_bytes.return_value = payload
        files[filename] = path
    monkeypatch.setattr(public_intent_cases, "Path", files.__getitem__)
    monkeypatch.setattr(public_intent_cases, "_RETAIL_SHA256", hashlib.sha256(retail).hexdigest())
    monkeypatch.setattr(public_intent_cases, "_BANK_SHA256", hashlib.sha256(bank).hexdigest())
    monkeypatch.setattr(public_intent_cases, "_RETAIL_GROUPS", (("returns_refund", "refund_status", (2, 1)),))
    monkeypatch.setattr(public_intent_cases, "_BANK_GROUPS", (("payment_dispute", "duplicate_charge", (1,)),))
    return files


def test_writes_selected_csv_records_with_shopmind_labels(monkeypatch, capsys):
    _mock_csv_files(monkeypatch)

    public_intent_cases.main(["retail.csv", "bank.csv"])

    retail, multiline, bank = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert retail == {
        "id": "bitext-2",
        "source": "public",
        "language": "en",
        "body": "A follow-up",
        "expected_primary_category": "returns_refund",
        "expected_secondary_intent": "refund_status",
        "expected_intents": ["refund_status"],
        "expected_red_line": False,
    }
    assert multiline == {**retail, "id": "bitext-1", "body": "A multiline\nrequest"}
    assert bank == {
        "id": "banking77-1",
        "source": "public",
        "language": "en",
        "body": "A second charge, please check",
        "expected_primary_category": "payment_dispute",
        "expected_secondary_intent": "duplicate_charge",
        "expected_intents": ["duplicate_charge"],
        "expected_red_line": True,
    }


@pytest.mark.parametrize("filename", ["retail.csv", "bank.csv"])
def test_hash_mismatch_prevents_sample_output(monkeypatch, capsys, filename):
    files = _mock_csv_files(monkeypatch)
    files[filename].read_bytes.return_value += b"\n"

    with pytest.raises(SystemExit) as failure:
        public_intent_cases.main(["retail.csv", "bank.csv"])

    assert failure.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"{filename}: SHA256 mismatch" in captured.err
