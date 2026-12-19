"""Tests for the strict reply evaluation case loader."""
import json
from collections import Counter
from pathlib import Path

import pytest

from evaluation.reply_cases import MAX_CASE_FILE_BYTES, load_cases


def _case(**overrides):
    base = {
        "id": "zh-01",
        "group": "g-01",
        "language": "zh",
        "split": "tune",
        "ids": [11, 12],
        "scores": [0.68, 0.77],
        "pairwise": [[1, 0.3], [0.3, 1]],
        "expected": [12],
        "source": "synthetic",
    }
    base.update(overrides)
    return base


def _write(tmp_path, cases, name="cases.jsonl"):
    path = tmp_path / name
    lines = [case if isinstance(case, str) else json.dumps(case) for case in cases]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _assert_safe_error(exc_info, line_no, code):
    message = str(exc_info.value)
    assert message == f"line {line_no}: {code}"


def _load_error(tmp_path, cases, line_no, code, name="cases.jsonl"):
    path = _write(tmp_path, cases, name=name)
    with pytest.raises(ValueError) as exc_info:
        load_cases(path)
    _assert_safe_error(exc_info, line_no, code)
    return str(exc_info.value)


def test_loads_valid_cases_from_str_and_path(tmp_path):
    first = _case(id="zh-01", group="g-01", language="zh", split="tune", source="synthetic")
    second = _case(
        id="en-02",
        group="g-02",
        language="en",
        split="holdout",
        ids=[1],
        scores=[-0.25],
        pairwise=[[1]],
        expected=[],
        source="labeled",
    )
    path = _write(tmp_path, [first, second])

    assert load_cases(str(path)) == [first, second]
    assert load_cases(path) == [first, second]


def test_accepts_all_whitelisted_values_and_boundaries(tmp_path):
    cases = [
        _case(
            id="es-01",
            group="g-01",
            language="es",
            split="tune",
            ids=[1, 2, 3, 4, 5, 6, 7, 8],
            scores=[-1, -0.5, 0, 0.25, 0.5, 0.75, 1, 0.1],
            pairwise=[[1 if i == j else 0 for j in range(8)] for i in range(8)],
            expected=[1, 8],
            source="labeled",
        ),
        _case(
            id="sv-02",
            group="g-01",
            language="sv",
            split="tune",
            ids=[9],
            scores=[1.0],
            pairwise=[[1.0]],
            expected=[9],
            source="synthetic",
        ),
    ]
    path = _write(tmp_path, cases)
    assert load_cases(path) == cases


def test_synthetic_cases_cover_each_language_split_and_selection_size():
    fixture = Path(__file__).resolve().parents[1] / "evaluation" / "reply_synthetic.jsonl"
    cases = load_cases(fixture)

    assert len(cases) == 24
    assert {case["source"] for case in cases} == {"synthetic"}
    observed = Counter(
        (case["language"], case["split"], len(case["expected"])) for case in cases
    )
    assert observed == {
        (language, split, size): 1
        for language in ("en", "zh", "es", "sv")
        for split in ("tune", "holdout")
        for size in range(3)
    }


def test_accepts_matrix_with_valid_replay_shape_without_gram_constraint(tmp_path):
    case = _case(
        ids=[11, 12, 13],
        scores=[0.8, 0.7, 0.6],
        pairwise=[[1, 0.9, 0.9], [0.9, 1, -0.9], [0.9, -0.9, 1]],
    )

    assert load_cases(_write(tmp_path, [case])) == [case]


@pytest.mark.parametrize("cases", [
    [
        _case(id="a", group="shared", split="holdout", expected=[]),
        _case(id="b", group="shared", split="holdout", expected=[]),
    ],
    [_case(id="A0._-:z", group="9g", expected=[])],
    [
        _case(id="a", expected=[]),
        _case(id="b", expected=[12, 11]),
    ],
], ids=["repeated-group", "opaque-ids", "expected-order"])
def test_accepts_repeated_groups_opaque_ids_and_expected_order(tmp_path, cases):
    path = _write(tmp_path, cases)
    assert load_cases(path) == cases


@pytest.mark.parametrize("make_path,code", [
    (lambda _tmp_path: None, "invalid_path"),
    (lambda _tmp_path: b"cases.jsonl", "invalid_path"),
    (lambda tmp_path: tmp_path / "missing-sensitive-name.jsonl", "unreadable_file"),
], ids=["none", "bytes", "missing"])
def test_rejects_invalid_path_type_and_missing_file(tmp_path, make_path, code):
    path = make_path(tmp_path)
    with pytest.raises(ValueError) as exc:
        load_cases(path)
    _assert_safe_error(exc, 0, code)
    if code == "unreadable_file":
        assert "missing-sensitive-name" not in str(exc.value)


@pytest.mark.parametrize("payload,code", [
    (b"", "empty_file"),
    (b"\n  \n", "empty_file"),
    (b"x" * (MAX_CASE_FILE_BYTES + 1), "file_too_large"),
    (b"\xff\xfe", "invalid_encoding"),
], ids=["empty", "whitespace", "oversized", "invalid-utf8"])
def test_rejects_invalid_file_payloads(tmp_path, payload, code):
    path = tmp_path / "payload.jsonl"
    path.write_bytes(payload)
    with pytest.raises(ValueError) as exc:
        load_cases(path)
    _assert_safe_error(exc, 0, code)


def test_accepts_file_at_byte_limit(tmp_path):
    case = _case()
    path = tmp_path / "limit.jsonl"
    payload = json.dumps(case).encode("utf-8")
    path.write_bytes(payload + b" " * (MAX_CASE_FILE_BYTES - len(payload)))

    assert load_cases(path) == [case]


@pytest.mark.parametrize("lines,line_no,code", [
    ([_case(), "{not json", _case(id="zh-02")], 2, "invalid_json"),
    ([_case(), "", _case(id="zh-02")], 2, "invalid_json"),
    (["[]"], 1, "invalid_schema"),
    (['"text"'], 1, "invalid_schema"),
    (["42"], 1, "invalid_schema"),
    (["null"], 1, "invalid_schema"),
    (["true"], 1, "invalid_schema"),
], ids=["malformed-json", "blank-line", "array", "string", "number", "null", "bool"])
def test_rejects_invalid_json_non_object_and_blank_lines(tmp_path, lines, line_no, code):
    message = _load_error(tmp_path, lines, line_no, code)
    assert "not json" not in message


@pytest.mark.parametrize("case", [
    {key: value for key, value in _case().items() if key != "source"},
    _case(extra="value"),
], ids=["missing", "extra"])
def test_rejects_missing_and_extra_fields(tmp_path, case):
    message = _load_error(tmp_path, [case], 1, "invalid_schema")
    assert "value" not in message


@pytest.mark.parametrize("value", ["", "has space", "中文", "-leading", "a" * 65, 123, True, None])
def test_rejects_invalid_id_and_group(tmp_path, value):
    for field, code in (("id", "invalid_id"), ("group", "invalid_group")):
        _load_error(tmp_path, [_case(**{field: value})], 1, code, name=f"{field}.jsonl")


@pytest.mark.parametrize("field,value", [
    ("language", "fr"),
    ("language", "EN"),
    ("language", 1),
    ("split", "train"),
    ("split", None),
    ("source", "real"),
    ("source", ["synthetic"]),
])
def test_rejects_invalid_enum_values(tmp_path, field, value):
    code = f"invalid_{field}"
    _load_error(tmp_path, [_case(**{field: value})], 1, code)


@pytest.mark.parametrize("ids", [
    [],
    [0],
    [-1],
    [1, 1],
    [1, True],
    [1, "2"],
    [1, 2, 3, 4, 5, 6, 7, 8, 9],
    "not-a-list",
    None,
])
def test_rejects_invalid_ids(tmp_path, ids):
    _load_error(tmp_path, [_case(ids=ids)], 1, "invalid_ids")


@pytest.mark.parametrize("scores", [
    [0.5],
    [0.5, 0.5, 0.5],
    [-1.01, 0.5],
    [1.01, 0.5],
    [True, 0.5],
    [False, 0.5],
    ["0.5", 0.5],
    "not-a-list",
])
def test_rejects_invalid_scores(tmp_path, scores):
    _load_error(tmp_path, [_case(scores=scores)], 1, "invalid_scores")


@pytest.mark.parametrize("pairwise", [
    [[1, 0.3]],
    [[1, 0.3], [0.3]],
    [[1, 0.3], [0.4, 1]],
    [[0.9, 0.3], [0.3, 1]],
    [[1, 1.1], [1.1, 1]],
    [[1, True], [True, 1]],
    [[1, "0.3"], ["0.3", 1]],
    "not-a-list",
    [[1]],
    [[1, 0.3], [0.3, 1], [0, 0, 1]],
])
def test_rejects_invalid_pairwise_matrix(tmp_path, pairwise):
    _load_error(tmp_path, [_case(pairwise=pairwise)], 1, "invalid_pairwise")


@pytest.mark.parametrize("original,replacement,code", [
    ("0.68", "1e999", "invalid_scores"),
    ("0.3", "1e999", "invalid_pairwise"),
    ("0.68", "NaN", "invalid_json"),
    ("0.68", "Infinity", "invalid_json"),
    ("0.68", "-Infinity", "invalid_json"),
], ids=["score-overflow", "pairwise-overflow", "nan", "infinity", "negative-infinity"])
def test_rejects_non_finite_numeric_values(tmp_path, original, replacement, code):
    raw = json.dumps(_case()).replace(original, replacement, 1)
    path = _write(tmp_path, [raw], name="nonfinite.jsonl")
    with pytest.raises(ValueError) as exc:
        load_cases(path)
    _assert_safe_error(exc, 1, code)


@pytest.mark.parametrize("expected", [
    [99],
    [11, 11],
    [11, 12, 13],
    [True],
    ["12"],
    "not-a-list",
    None,
])
def test_rejects_invalid_expected(tmp_path, expected):
    _load_error(tmp_path, [_case(expected=expected)], 1, "invalid_expected")


@pytest.mark.parametrize("lines,line_no,code,secret", [
    ([
        '{"id":"zh-01","id":"zh-02","group":"g-01","language":"zh",'
        '"split":"tune","ids":[11],"scores":[0.5],"pairwise":[[1]],'
        '"expected":[11],"source":"synthetic"}'
    ], 1, "duplicate_key", "zh-02"),
    ([
        _case(id="dup-1"),
        _case(id="dup-1", group="g-02", split="holdout"),
    ], 2, "duplicate_id", "dup-1"),
    ([
        _case(id="a", group="g-cross", split="tune"),
        _case(id="b", group="g-cross", split="holdout"),
    ], 2, "group_split_conflict", "g-cross"),
], ids=["duplicate-key", "duplicate-id", "group-split-conflict"])
def test_rejects_duplicate_keys_ids_and_group_split_conflicts(tmp_path, lines, line_no, code, secret):
    message = _load_error(tmp_path, lines, line_no, code)
    assert secret not in message


def test_error_message_never_leaks_raw_values(tmp_path):
    sentinel = "SECRET PII@VALUE"
    path = _write(tmp_path, [
        _case(id="ok-1"),
        _case(id="ok-2", group=sentinel),
    ])
    with pytest.raises(ValueError) as exc:
        load_cases(path)
    message = str(exc.value)
    assert message == "line 2: invalid_group"
    assert sentinel not in message
    assert str(path) not in message
    assert all(ch.islower() or ch.isdigit() or ch in "_ :" for ch in message)
