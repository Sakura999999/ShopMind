import random
import re

import pytest

from evaluation.r3_groups import partition


def row(rid, thread="", orders=(), body=""):
    return {
        "id": rid,
        "thread": thread,
        "orders": list(orders),
        "body": body,
    }


def test_empty_inputs():
    assert partition([], []) == ({}, set())
    assert partition([], [row("n1", body="独立正文")]) == (
        {"n1": "G001"},
        set(),
    )
    assert partition([row("h1", body="历史正文")], []) == ({}, set())


def test_duplicate_body_excludes_new_group_touching_history():
    history = [
        row(
            "h1",
            thread="H-1",
            orders=["HO-1"],
            body="订单12345已发货，请注意查收。",
        )
    ]
    fresh = [
        row(
            "n1",
            thread="N-1",
            orders=["NO-1"],
            body="订单67890已发货，请注意查收。",
        ),
        row(
            "n2",
            thread="N-2",
            orders=["NO-2"],
            body="订单24680已发货，请注意查收！",
        ),
        row(
            "n3",
            thread="N-3",
            orders=["NO-3"],
            body="系统维护通知：今晚十点至十二点进行数据库升级，期间服务不可用。",
        ),
    ]

    accepted, excluded = partition(history, fresh)

    assert accepted == {"n3": "G001"}
    assert excluded == {"n1", "n2"}


def test_cross_set_transitivity_via_thread_and_orders():
    history = [
        row("h1", thread="TH", orders=["O1"], body="历史记录甲"),
        row("h2", thread="TH2", orders=["O2"], body="历史记录乙"),
    ]
    fresh = [
        row("n1", thread="TH", orders=[], body="新记录甲"),
        row("n2", thread="TX", orders=["O1"], body="新记录乙"),
        row("n3", thread="TX", orders=[], body="新记录丙"),
        row("n4", thread="TY", orders=["O9"], body="独立记录丁"),
        row("n5", thread="TZ", orders=["O9"], body="独立记录戊"),
        row("n6", thread="TZ", orders=[], body="独立记录己"),
        row("n7", thread="TW", orders=["O10"], body="独立记录庚"),
    ]

    accepted, excluded = partition(history, fresh)

    assert accepted == {
        "n4": "G001",
        "n5": "G001",
        "n6": "G001",
        "n7": "G002",
    }
    assert excluded == {"n1", "n2", "n3"}


def test_new_only_groups_and_stable_names():
    fresh = [
        row("a", thread="A", orders=["O1"], body="甲组完全不同的正文内容一"),
        row("b", thread="B", orders=["O1", "O2"], body="乙组另一段毫无关联的正文二"),
        row("c", thread="C", orders=["O2"], body="丙组第三段独立正文内容三"),
        row("d", thread="D", orders=[], body="丁组第四段独立正文内容四"),
        row("e", thread="E", orders=[], body="丁组第四段独立正文内容四"),
        row("f", thread="F", orders=[], body="戊组第五段独立正文内容五"),
    ]

    accepted, excluded = partition([], fresh)

    assert accepted == {
        "a": "G001",
        "b": "G001",
        "c": "G001",
        "d": "G002",
        "e": "G002",
        "f": "G003",
    }
    assert excluded == set()


def test_near_duplicate_long_texts_and_unrelated():
    fresh = [
        row(
            "a",
            thread="A",
            body="您好，您的订单12345已经发货，预计明天送达，请注意查收。",
        ),
        row(
            "b",
            thread="B",
            body="您好，您的订单67890已经发货，预计明天送达，请注意查收！",
        ),
        row(
            "c",
            thread="C",
            body="您好，您的订单11111已经退款，退款金额将原路退回，请耐心等待。",
        ),
        row(
            "d",
            thread="D",
            body="系统维护通知：今晚十点至十二点进行数据库升级，期间服务不可用。",
        ),
    ]

    accepted, excluded = partition([], fresh)

    assert accepted == {"a": "G001", "b": "G001", "c": "G002", "d": "G003"}
    assert excluded == set()


def test_near_duplicate_history_excludes_transitively():
    history = [
        row(
            "h",
            body="您好，您的订单12345已经发货，预计明天送达，请注意查收。",
        )
    ]
    fresh = [
        row(
            "n1",
            thread="A",
            body="您好，您的订单67890已经发货，预计明天送达，请注意查收！",
        ),
        row(
            "n2",
            thread="B",
            body="您好，您的订单11111已经发货，预计明天送达，请注意查收！",
        ),
        row(
            "n3",
            thread="C",
            body="您好，您的订单22222已经退款，退款金额将原路退回，请耐心等待。",
        ),
    ]

    accepted, excluded = partition(history, fresh)

    assert accepted == {"n3": "G001"}
    assert excluded == {"n1", "n2"}


def test_negation_is_preserved():
    fresh = [
        row("a", body="订单12345已发货，请注意查收"),
        row("b", body="订单67890未发货，请注意查收"),
        row("c", body="订单11111已发货，请注意查收"),
        row("d", body="您的退款申请已通过，请等待到账"),
        row("e", body="您的退款申请未通过，请等待到账"),
        row("f", body="I will not refund this order"),
        row("g", body="I will refund this order"),
        row("h", body="不退款申请"),
        row("i", body="退款申请"),
    ]

    accepted, excluded = partition([], fresh)

    assert accepted == {
        "a": "G001",
        "b": "G002",
        "c": "G001",
        "d": "G003",
        "e": "G004",
        "f": "G005",
        "g": "G006",
        "h": "G007",
        "i": "G008",
    }
    assert excluded == set()


def test_normalization_nfkc_case_whitespace_placeholders():
    fresh = [
        row("a", body="  ＲＥＦＵＮＤ   Order 12345  Please!  "),
        row("b", body="refund order 67890 please!"),
        row("c", body="退款订单１２３４５，请处理"),
        row("d", body="退款订单６７８９０，请处理"),
        row("e", body="你好 世界"),
        row("f", body="你好世界"),
        row("g", body="请联系 user123@example.com 处理订单 A-9988"),
        row("h", body="请联系 other@example.org 处理订单 B-1001"),
        row("i", body="访问 https://a.example.com/path/123 ，然后退款"),
        row("j", body="访问 https://b.example.org/other/456 ，然后退款"),
    ]

    accepted, excluded = partition([], fresh)

    assert accepted == {
        "a": "G001",
        "b": "G001",
        "c": "G002",
        "d": "G002",
        "e": "G003",
        "f": "G003",
        "g": "G004",
        "h": "G004",
        "i": "G005",
        "j": "G005",
    }
    assert excluded == set()


def test_short_texts_and_placeholder_only_do_not_merge():
    fresh = [
        row("a", body="   "),
        row("b", body="12345"),
        row("c", body="****"),
        row("d", body="[REDACTED]"),
        row("e", body="???"),
        row("f", body="好的"),
        row("g", body="好的"),
        row("h", body="订单123"),
        row("i", body="订单456"),
        row("j", body="订单 789"),
    ]

    accepted, excluded = partition([], fresh)

    assert accepted == {
        "a": "G001",
        "b": "G002",
        "c": "G003",
        "d": "G004",
        "e": "G005",
        "f": "G006",
        "g": "G006",
        "h": "G007",
        "i": "G007",
        "j": "G007",
    }
    assert excluded == set()


def test_short_chinese_near_duplicates():
    fresh = [
        row("a", body="订单已发货"),
        row("b", body="订单已经发货"),
        row("c", body="今天发货"),
        row("d", body="明天发货"),
        row("e", body="快递已到，请取件"),
        row("f", body="快递已到，请尽快取件"),
        row("g", body="快递已到，请勿取件"),
    ]

    accepted, excluded = partition([], fresh)

    assert accepted == {
        "a": "G001",
        "b": "G001",
        "c": "G002",
        "d": "G003",
        "e": "G004",
        "f": "G004",
        "g": "G005",
    }
    assert excluded == set()


def test_blank_or_missing_thread_and_orders_do_not_link():
    history = [
        row("h1", thread="", orders=[], body="   "),
        row("h2", thread="   ", orders=[""], body="12345"),
        row("h3", thread="T", orders=["O"], body="历史有效正文"),
    ]
    fresh = [
        row("n1", thread="", orders=[], body="   "),
        row("n2", thread="   ", orders=["", "  "], body="12345"),
        row("n3", thread="O", orders=[], body="新正文甲"),
        row("n4", thread="OTHER", orders=["T"], body="新正文乙"),
        row("n5", thread="T", orders=[], body="新正文丙"),
        row("n6", thread="OTHER2", orders=["O"], body="新正文丁"),
    ]

    accepted, excluded = partition(history, fresh)

    assert accepted == {
        "n1": "G001",
        "n2": "G002",
        "n3": "G003",
        "n4": "G004",
    }
    assert excluded == {"n5", "n6"}


def test_tolerates_string_orders_and_missing_optional_fields():
    history = [
        {
            "id": "h",
            "thread": "T",
            "orders": "O1",
            "body": "历史",
        }
    ]
    fresh = [
        {
            "id": "n",
            "thread": "",
            "orders": ["O1"],
            "body": "新正文",
        },
        {"id": "only-id"},
    ]

    accepted, excluded = partition(history, fresh)

    assert accepted == {"only-id": "G001"}
    assert excluded == {"n"}


class _GuardedRow(dict):
    _FORBIDDEN = {"label", "prediction", "pred", "score", "target", "y_true", "y_pred"}

    def __getitem__(self, key):
        if key in self._FORBIDDEN:
            raise AssertionError(f"must not read {key}")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in self._FORBIDDEN:
            raise AssertionError(f"must not read {key}")
        return super().get(key, default)


def test_ignores_label_and_prediction_fields_and_is_deterministic():
    history = [
        _GuardedRow(
            id="h1",
            thread="T1",
            orders=["O1"],
            body="历史订单123已发货，请注意查收。",
            label="exclude",
            prediction="drop",
        )
    ]
    fresh = [
        _GuardedRow(
            id="n1",
            thread="T1",
            orders=[],
            body="新订单456已发货，请注意查收。",
            label="accept",
            prediction="keep",
        ),
        _GuardedRow(
            id="n2",
            thread="T2",
            orders=["O2"],
            body="完全独立的另一段正文内容。",
            label="exclude",
            prediction="drop",
        ),
        _GuardedRow(
            id="n3",
            thread="T3",
            orders=["O2"],
            body="完全独立的另一段正文内容。",
            label="accept",
            prediction="keep",
        ),
    ]

    first = partition(history, fresh)
    second = partition(history, fresh)

    assert first == second == ({"n2": "G001", "n3": "G001"}, {"n1"})


def test_group_names_are_opaque_and_stable_with_unrelated_history():
    fresh = [
        row("a", thread="TA", orders=["OA"], body="甲组独立正文内容一"),
        row("b", thread="TB", orders=["OB"], body="乙组独立正文内容二"),
    ]
    unrelated_history = [
        row(
            "h",
            thread="TH",
            orders=["OH"],
            body="系统维护通知：今晚十点进行数据库升级。",
        )
    ]

    base = partition([], fresh)
    with_history = partition(unrelated_history, fresh)

    assert base == with_history == ({"a": "G001", "b": "G002"}, set())
    assert all(re.fullmatch(r"G\d{3,}", name) for name in base[0].values())
    assert "a" not in base[0].values()
    assert "TA" not in base[0].values()
    assert "OA" not in base[0].values()


def test_duplicate_or_missing_ids_raise_clear_errors():
    with pytest.raises(ValueError):
        partition(
            [row("same", thread="T1", body="历史正文")],
            [row("same", thread="T2", body="新正文")],
        )
    with pytest.raises(ValueError):
        partition([], [row("dup", body="一"), row("dup", body="二")])
    with pytest.raises(ValueError):
        partition([], [{"thread": "T", "body": "缺 id"}])
    with pytest.raises(TypeError):
        partition(["not a row"], [])


def test_handles_thousand_rows_offline():
    rng = random.Random(20240517)
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    fresh = []
    for i in range(1000):
        body = " ".join(
            "".join(rng.choice(alphabet) for _ in range(5)) for _ in range(8)
        )
        fresh.append(row(f"n{i}", thread=f"T{i}", orders=[f"O{i}"], body=body))

    accepted, excluded = partition([], fresh)

    assert excluded == set()
    assert len(accepted) == 1000
    assert len(set(accepted.values())) == 1000
    assert accepted["n0"] == "G001"
    assert accepted["n999"] == "G1000"
