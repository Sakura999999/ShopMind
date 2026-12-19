"""Checks for the standalone, offline reply evaluation report."""
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluation import reply_report


ROOT = Path(__file__).resolve().parents[1]


def _case(case_id, *, candidate=11, score=0.52, expected=(), split="tune", source="synthetic"):
    return {
        "id": case_id,
        "group": f"private-group-{case_id}",
        "language": case_id.split("-")[0],
        "split": split,
        "source": source,
        "ids": [candidate],
        "scores": [score],
        "pairwise": [[1]],
        "expected": list(expected),
    }


def _run(path):
    return subprocess.run(
        [sys.executable, "-B", "-S", "-m", "evaluation.reply_report", str(path)],
        cwd=ROOT,
        env={**os.environ, "PYTHON_DOTENV_DISABLED": "1"},
        capture_output=True,
        encoding="utf-8",
        check=False,
    )


def test_report_cli_shows_live_evaluation_with_failure_first(tmp_path):
    path = tmp_path / "private-input-path.jsonl"
    cases = [
        _case("zh-01", expected=[11]),
        _case("es-01", split="holdout"),
        _case("es-02", score=0.8, expected=[11], split="holdout"),
        _case("en-01", expected=[11], source="labeled"),
        _case("sv-01", candidate=31, split="holdout", source="labeled"),
        _case("sv-02", expected=[11], split="holdout", source="labeled"),
    ]
    path.write_text("".join(f"{json.dumps(case)}\n" for case in cases), encoding="utf-8")
    original = path.read_bytes()

    result = _run(path)

    assert result.returncode == 0, result.stderr
    assert not result.stderr
    assert path.read_bytes() == original
    page = result.stdout
    assert page.startswith('<!doctype html>\n<html lang="zh-CN">')
    assert "<script" not in page and "https://" not in page and "http://" not in page
    assert "private-input-path" not in page and "private-group-" not in page
    assert "不自动上线" in page
    assert "未达到验收条件" in page
    assert "holdout_regression.sv.empty_set_false_recall" in page
    acceptance = page[page.index('<section id="acceptance">'):page.index('<section id="experts">')]
    assert "留出集 F1" in acceptance
    assert (
        '<strong>标注</strong> 0.0%<span class="arrow">→</span><strong class="good">66.7%</strong> '
        '<span class="tag good">改善 66.7 个百分点</span> <small>2 例</small>'
    ) in acceptance
    assert (
        '<strong>合成</strong> 100.0%<span class="arrow">→</span><strong class="bad">66.7%</strong> '
        '<span class="tag bad">退步 33.3 个百分点</span> <small>2 例 · 仅供观察</small>'
    ) in acceptance
    assert "<dt>转人工判定</dt><dd>12 / 12</dd>" in page
    assert "<dt>回复段顺序</dt><dd>12 / 12</dd>" in page
    for source in ("标注", "合成"):
        for split in ("留出集（holdout）", "调参集（tune）"):
            assert f"<h3>{source}{split}</h3>" in page
    assert "<th scope=\"row\">瑞典语</th>" in page

    failure = page.index("<code>sv-01</code>")
    assert failure < page.index("<code>en-01</code>")
    sample = page[failure:page.index("</details>", failure)]
    assert "候选误召回" in sample
    assert "期望 <code>∅</code>" in sample
    assert "基线实际 <code>∅</code>" in sample
    assert "候选实际 <code>[31]</code>" in sample
    assert '<th scope="row">31</th><td>0.52</td>' in sample
    assert '低于最低相似度<code>below_min_score</code>' in sample
    assert '已选中<code>selected</code>' in sample


def test_report_escapes_trace_details_and_tunes_once(monkeypatch):
    real_report = reply_report._report
    real_trace = reply_report._trace
    calls = []

    def tracked_report(cases, case, tune):
        calls.append((case, tune))
        return real_report(cases, case, tune)

    def trace_with_markup(case, policy):
        trace = real_trace(case, policy)
        trace["candidates"][0]["reason"] = '<tag title="x">&'
        return trace

    monkeypatch.setattr(reply_report, "_report", tracked_report)
    monkeypatch.setattr(reply_report, "_trace", trace_with_markup)
    cases = [_case(f"en-{number:02}", expected=[11]) for number in range(10)]
    page = reply_report.render_report(cases)

    assert calls == [(None, True)]
    assert '仅供观察' in page and 'synthetic_only' in page
    assert '<li><strong>标注</strong> 无留出样本</li>' in page
    assert '<li><strong>合成</strong> 无留出样本</li>' in page
    assert '<h3>合成调参集（tune）</h3>' in page
    assert '<h3>标注调参集（tune）</h3>' not in page
    assert '<h3>标注留出集（holdout）</h3>' not in page
    assert '<h3>合成留出集（holdout）</h3>' not in page
    assert '<tag title="x">' not in page
    assert '<code>&lt;tag title=&quot;x&quot;&gt;&amp;</code>' in page
    assert '展示 8 / 10 例' in page


def test_report_cli_reports_invalid_input_without_echoing_it(tmp_path):
    path = tmp_path / "private-input-path.jsonl"
    path.write_text("private input body", encoding="utf-8")

    result = _run(path)

    assert result.returncode == 2
    assert not result.stdout
    assert result.stderr == "reply_report: line 1: invalid_json\n"
