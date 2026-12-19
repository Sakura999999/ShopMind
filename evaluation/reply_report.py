"""Render an offline HTML report with `python -m evaluation.reply_report DATA.jsonl`."""
from __future__ import annotations

import argparse
from html import escape
from typing import Any

from core.email_retrieval import RetrievalPolicy
from evaluation.agent_replay import replay
from evaluation.reply_cases import load_cases
from evaluation.reply_eval import _report, _trace


_LANGUAGES = {"en": "英语", "zh": "中文", "es": "西语", "sv": "瑞典语"}
_SPLITS = {"holdout": "留出集（holdout）", "tune": "调参集（tune）"}
_SOURCES = {"labeled": "标注", "synthetic": "合成"}
_METRICS = {
    "precision": "精确率",
    "recall": "召回率",
    "f1": "F1",
    "ordered_exact_match": "顺序完全匹配率",
    "empty_set_false_recall": "空集误召回率",
}
_REASONS = {
    "synthetic_only": "当前只有合成样本，结果用于观察。",
    "incomplete_labeled_holdout_coverage": "标注留出集需要同时覆盖有期望候选和期望为空的样本。",
    "default_policy_retained": "搜索后保留了默认策略。",
}
_TRACE_REASONS = {
    "below_min_score": "低于最低相似度",
    "beyond_max_gap": "与最高分的差距超出上限",
    "near_duplicate": "与已选候选过于相似",
    "selection_limit": "已达到选取数量上限",
    "selected": "已选中",
}
_STATUSES = {
    "observe_only": "仅供观察",
    "rejected": "未达到验收条件",
    "eligible": "达到离线验收条件",
}
_EXPERT_CHECKS = {"roles": "专家角色", "requires_human": "转人工判定", "segments": "回复段顺序"}
_REPLAY_LIMIT = 8

_STYLE = """
:root{color-scheme:light;--ink:#1b2c3a;--muted:#4f6371;--line:#d7e1e7;--paper:#f2f6f8;--dark:#142e3b}
*{box-sizing:border-box} body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.6 system-ui,sans-serif}
main{max-width:1070px;margin:auto;padding:28px 20px 48px} h1,h2,h3,p{margin:0}
h1{font-size:clamp(1.9rem,5vw,2.85rem);line-height:1.2} h2{font-size:1.2rem} h3{font-size:1rem}
header{background:var(--dark);color:#f6fbfc;padding:clamp(20px,4vw,40px);border-radius:16px}
header p{margin-top:9px;color:#c7e4e9} nav{display:flex;gap:8px 20px;flex-wrap:wrap;margin-top:18px}
nav a{color:#f6fbfc;text-underline-offset:4px} :focus-visible{outline:3px solid #27889b;outline-offset:3px}
section{background:#fff;border:1px solid var(--line);border-radius:13px;padding:clamp(14px,3vw,24px);margin-top:14px}
.intro,.note{color:var(--muted);margin-top:4px}.note{font-size:.9rem}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(128px,1fr));gap:8px;margin:12px 0}
.stats div{background:var(--paper);padding:9px 12px;border-radius:8px}
.stats dt{font-size:.87rem;color:var(--muted)}.stats dd{margin:1px 0 0;font-size:1.25rem;font-weight:700}
.tag{display:inline-block;border-radius:6px;padding:1px 7px;font-size:.82rem;font-weight:650;background:#e8eff3;color:#314e60}
.good{color:#17624d}.bad{color:#972e20}.tag.good{background:#dff4e9}.tag.bad{background:#fce8e5}
.holdout{border:1px solid var(--line);border-radius:8px;padding:8px 12px;margin-top:10px}
.holdout h3 small,.holdout li small{color:var(--muted);font-weight:400}
.holdout ul{display:flex;flex-wrap:wrap;gap:4px 20px;list-style:none;margin:3px 0 0;padding:0}
.reasons{margin:8px 0 0;padding-inline-start:1.4rem}.reasons code{margin-inline-start:.4rem}
.subsection{margin-top:16px}.subsection h3{margin-bottom:4px}
.scroll{overflow-x:auto}.scroll:focus-visible{outline-offset:-3px}
table{font-variant-numeric:tabular-nums;border-collapse:collapse;width:100%;text-align:left}
th,td{padding:6px 9px;border-bottom:1px solid var(--line);vertical-align:top}
thead th{font-size:.87rem;background:var(--paper);white-space:nowrap}tbody th{font-weight:600}
.comparison td{white-space:nowrap}.arrow{padding:0 5px;color:var(--muted)}
code{font-size:.86em;overflow-wrap:anywhere}details{border:1px solid var(--line);border-radius:8px;margin-top:8px}
summary{cursor:pointer;padding:8px 11px;font-weight:650}summary .tag{margin-inline-start:6px}
.details-body{padding:0 11px 10px}.details-body p{margin:5px 0 9px}
.trace-reason code{display:block;color:var(--muted)}
"""


def _text(value: object) -> str:
    return escape(str(value), quote=True)


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _comparison(before: float | None, after: float | None, metric: str) -> str:
    if before is None and after is None:
        return "—"
    tone = ""
    if before is not None and after is not None and before != after:
        improved = after < before if metric == "empty_set_false_recall" else after > before
        tone = ' class="good"' if improved else ' class="bad"'
    return (
        f'{_percent(before)}<span class="arrow">→</span>'
        f'<strong{tone}>{_percent(after)}</strong>'
    )


def _table(heading: list[str], rows: list[str], title: str, extra_class: str = "") -> str:
    columns = "".join(f'<th scope="col">{_text(name)}</th>' for name in heading)
    return (
        f'<div class="scroll" tabindex="0" role="region" aria-label="{_text(title)}">'
        f'<table class="{extra_class}"><thead><tr>{columns}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def _acceptance_reason(reason: str) -> str:
    category, _, detail = reason.partition(".")
    if category == "insufficient_labeled_groups":
        return f"{_SPLITS[detail]}的标注组数不足。"
    if category == "holdout_regression":
        scope, _, metric = detail.partition(".")
        language = _LANGUAGES.get(scope, "整体")
        return f"标注留出集的{language}{_METRICS[metric]}退步。"
    return _REASONS.get(reason, reason)


def _summary_card(name: str, value: str) -> str:
    return f"<div><dt>{_text(name)}</dt><dd>{_text(value)}</dd></div>"


def _holdout_summary(retrieval: dict[str, Any]) -> str:
    baseline = retrieval["baseline"]["holdout"]["by_source"]
    tuning = retrieval["tuning"]["holdout"]["by_source"]
    shadow = retrieval.get("mode") == "shadow"
    items = []
    for source, label in _SOURCES.items():
        old, new = baseline[source]["overall"], tuning[source]["overall"]
        before, after = old["f1"], new["f1"]
        if before is None or after is None:
            items.append(f"<li><strong>{_text(label)}</strong> 无留出样本</li>")
            continue

        delta = after - before
        direction = "持平"
        tone = ""
        if delta:
            direction, tone = ("改善", "good") if delta > 0 else ("退步", "bad")
            points = abs(delta) * 100
            change = f"{points:.1f}" if points >= 0.1 else "不足 0.1"
            direction = f"{direction} {change} 个百分点"
        context = " · 仅供观察" if source == "synthetic" else ""
        items.append(
            f'<li><strong>{_text(label)}</strong> {_comparison(before, after, "f1")} '
            f'<span class="tag {tone}">{_text(direction)}</span> <small>{old["cases"]} 例{context}</small></li>'
        )
    candidate_label = "影子固定策略（仅观测）" if shadow else "候选"
    return f'<div class="holdout"><h3>留出集 F1 <small>基线 → {candidate_label}</small></h3><ul>{"".join(items)}</ul></div>'


def _acceptance_section(retrieval: dict[str, Any]) -> str:
    tuning = retrieval["tuning"]
    acceptance = tuning["acceptance"]
    groups = acceptance["labeled_groups"]
    minimum = acceptance["minimum_labeled_groups_per_split"]
    status = acceptance["status"]
    tone = {"eligible": "good", "rejected": "bad"}.get(status, "")
    reasons = "".join(
        f'<li>{_text(_acceptance_reason(reason))}<code>{_text(reason)}</code></li>'
        for reason in acceptance["reasons"]
    )
    reason_list = f'<ul class="reasons">{reasons}</ul>' if reasons else ""
    stats = "".join(
        _summary_card(f"标注{label}组数", f"{groups[split]} / {minimum}")
        for split, label in _SPLITS.items()
    )
    shadow = retrieval.get("mode") == "shadow"
    if shadow:
        stats += _summary_card("评估模式", f"影子比较（{retrieval['mode']}）")
        stats += _summary_card("策略版本", retrieval["version"])
        mode_note = (
            f'<p class="note"><strong>评估模式：</strong><code>{_text(retrieval["mode"])}</code>'
            f' · <strong>策略版本：</strong><code>{_text(retrieval["version"])}</code>'
            " · 固定策略仅观测，不参与调参，不自动推广。</p>"
        )
    else:
        source = _SOURCES.get(tuning["selection_source"], "无可调参样本")
        stats += _summary_card("调参来源", source)
        stats += _summary_card("试验策略数", str(tuning["configurations_evaluated"]))
        mode_note = ""
    return f"""
<section id="acceptance">
  <h2>检索验收 <span class="tag {tone}">{_text(_STATUSES[status])}</span></h2>
  <p class="intro"><strong>不自动上线。</strong>发布需要人工确认。</p>{mode_note}
  {_holdout_summary(retrieval)}
  <dl class="stats">{stats}</dl>{reason_list}
</section>"""


def _decision_value(value: object) -> str:
    if isinstance(value, list):
        return f"[{', '.join(map(str, value))}]" if value else "∅"
    return "是" if value is True else "否" if value is False else "未执行"


def _expert_section(expert: dict[str, Any]) -> str:
    cases = sorted(expert["cases"], key=lambda case: (case["passed"], case["id"]))
    stats = [_summary_card("整例通过", f"{expert['passed']} / {expert['total']}")]
    for key, label in _EXPERT_CHECKS.items():
        correct = sum(
            "error" not in case["actual"] and case["actual"][key] == case["expected"][key]
            for case in cases
        )
        stats.append(_summary_card(label, f"{correct} / {expert['total']}"))

    rows = []
    for case in cases:
        status = '<strong class="good">通过</strong>' if case["passed"] else '<strong class="bad">失败</strong>'
        decisions = []
        for key in _EXPERT_CHECKS:
            before = _text(_decision_value(case["expected"][key]))
            after = _text(_decision_value(case["actual"][key]))
            decisions.append(f'<td>{before}<span class="arrow">→</span>{after}</td>')
        error = case["actual"].get("error")
        if error:
            status += f" <code>{_text(error)}</code>"
        rows.append(
            f'<tr><th scope="row"><code>{_text(case["id"])}</code></th>'
            f"<td>{status}</td>{''.join(decisions)}</tr>"
        )
    table = _table(["场景 ID", "结果", *_EXPERT_CHECKS.values()], rows, "专家与回复段回归明细")
    return f"""
<section id="experts"><h2>专家与回复段回归</h2><dl class="stats">{"".join(stats)}</dl>
  <details><summary>{expert['total']} 个合成场景 · 期望 → 实际</summary><div class="details-body">{table}</div></details>
</section>"""


def _retrieval_section(retrieval: dict[str, Any]) -> str:
    baseline, tuning = retrieval["baseline"], retrieval["tuning"]
    shadow = retrieval.get("mode") == "shadow"
    tables = []
    for split, split_label in _SPLITS.items():
        for source, source_label in _SOURCES.items():
            before = baseline[split]["by_source"][source]
            after = tuning[split]["by_source"][source]
            if not before["overall"]["cases"]:
                continue
            groups = [("整体", before["overall"], after["overall"])]
            groups += [(label, before["by_language"][lang], after["by_language"][lang])
                       for lang, label in _LANGUAGES.items()]
            rows = []
            for label, old, new in groups:
                cells = "".join(f"<td>{_comparison(old[key], new[key], key)}</td>" for key in _METRICS)
                rows.append(f'<tr><th scope="row">{_text(label)}</th><td>{old["cases"]}</td>{cells}</tr>')
            title = f"{source_label}{split_label}"
            table = _table(["语言", "样本量", *_METRICS.values()], rows, title, "comparison")
            tables.append(f'<div class="subsection"><h3>{_text(title)}</h3>{table}</div>')

    policy_rows = [
        f'<tr><th scope="row"><code>{_text(key)}</code></th><td>{_text(value)}</td>'
        f'<td>{_text(tuning["policy"][key])}</td></tr>'
        for key, value in baseline["policy"].items()
    ]
    candidate_label = "影子" if shadow else "候选"
    policy = _table(["参数", "基线", candidate_label], policy_rows, "策略参数")
    intro = (
        "每格为基线 → 影子固定策略（仅观测）。空集误召回率衡量期望为空时错误返回候选的比例。"
        if shadow
        else "每格为基线 → 候选。空集误召回率衡量期望为空时错误返回候选的比例。"
    )
    return f"""
<section id="retrieval"><h2>检索指标</h2>
  <p class="intro">{intro}— 表示无可计算样本。</p>
  {"".join(tables)}
  <details><summary>策略参数</summary><div class="details-body">{policy}</div></details>
</section>"""


def _trace_reason_cell(reason: str) -> str:
    description = _TRACE_REASONS.get(reason, "")
    return f'<td class="trace-reason">{_text(description)}<code>{_text(reason)}</code></td>'


def _sample_replays(cases: list[dict[str, Any]], retrieval: dict[str, Any]) -> str:
    baseline = RetrievalPolicy(**retrieval["baseline"]["policy"])
    candidate = RetrievalPolicy(**retrieval["tuning"]["policy"])
    traces = []
    for case in cases:
        before = _trace(case, baseline)
        after = before if baseline == candidate else _trace(case, candidate)
        expected = case["expected"]
        candidate_matches = after["selected"] == expected
        false_recall = not expected and bool(after["selected"])
        rank = (
            candidate_matches, not false_recall, before["selected"] == expected,
            case["source"] != "labeled", case["split"] != "holdout", case["id"],
        )
        traces.append((rank, case, before, after))

    details = []
    for _, case, before, after in sorted(traces, key=lambda item: item[0])[:_REPLAY_LIMIT]:
        expected = case["expected"]
        if after["selected"] != expected:
            label, tone = ("候选误召回" if not expected else "候选未匹配"), "bad"
        elif before["selected"] != expected:
            label, tone = "候选修正", "good"
        else:
            label, tone = "两者均匹配", "good"
        identity = _text(case["id"])
        rows = [
            f'<tr><th scope="row">{_text(old["id"])}</th><td>{_text(old["score"])}</td>'
            f'{_trace_reason_cell(old["reason"])}{_trace_reason_cell(new["reason"])}</tr>'
            for old, new in zip(before["candidates"], after["candidates"], strict=True)
        ]
        decisions = _table(["候选 ID", "分数", "基线原因", "候选原因"], rows, f"{case['id']} 候选判定")
        metadata = f"{_SOURCES[case['source']]} · {_SPLITS[case['split']]} · {_LANGUAGES[case['language']]}"
        details.append(f"""
<details><summary><code>{identity}</code> · {_text(metadata)} <span class="tag {tone}">{label}</span></summary>
  <div class="details-body"><p>期望 <code>{_text(_decision_value(expected))}</code> ·
  基线实际 <code>{_text(_decision_value(before['selected']))}</code> ·
  候选实际 <code>{_text(_decision_value(after['selected']))}</code></p>{decisions}</div>
</details>""")
    note = f"展示 {len(details)} / {len(cases)} 例。优先查看候选错误，空集误召回排在前面。" if details else "没有可回放的样本。"
    return f'<section id="replays"><h2>检索样本回放</h2><p class="intro">{note}</p>{"".join(details)}</section>'


def render_report(cases: list[dict[str, Any]], shadow: bool = False) -> str:
    retrieval = _report(cases, None, False, shadow=True) if shadow else _report(cases, None, True)
    subtitle = (
        "专家分工、转人工判定和回复段回归 · 检索基线与影子固定策略对照"
        f"（{_text(retrieval['mode'])} · {_text(retrieval['version'])} · 仅观测）"
        if shadow
        else "专家分工、转人工判定和回复段回归 · 检索基线与候选对照"
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>邮件回复评测</title><style>{_STYLE}</style></head>
<body><main><header><h1>邮件回复评测</h1><p>{subtitle}</p>
<nav aria-label="报告目录"><a href="#acceptance">检索验收</a><a href="#experts">专家回归</a>
<a href="#retrieval">检索指标</a><a href="#replays">样本回放</a></nav></header>
{_acceptance_section(retrieval)}
{_expert_section(replay())}
{_retrieval_section(retrieval)}
{_sample_replays(cases, retrieval)}
</main></body></html>"""


class _Parser(argparse.ArgumentParser):
    def error(self, _message: str) -> None:
        self.exit(2, "reply_report: 参数无效。请使用 DATA.jsonl。\n")


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(description=__doc__)
    parser.add_argument("data", metavar="DATA.jsonl")
    parser.add_argument(
        "--shadow",
        action="store_true",
        help="compare the fixed shadow policy offline (observation only)",
    )
    args = parser.parse_args(argv)
    try:
        cases = load_cases(args.data)
    except ValueError as error:
        parser.exit(2, f"reply_report: {error}\n")
    print(render_report(cases, shadow=args.shadow))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
