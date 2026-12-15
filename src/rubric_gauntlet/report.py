"""Write audit results as JSON, a self-contained HTML page, and a console summary."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from .pipeline import TaskReport

VERDICT_ORDER = {"REJECT": 0, "REVISE": 1, "SHIP": 2}


def write_json(reports: list[TaskReport], path: Path, meta: dict) -> None:
    payload = {"meta": meta, "tasks": [r.to_dict() for r in reports]}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def console_summary(reports: list[TaskReport]) -> str:
    rows = [("TASK", "DOMAIN", "VERDICT", "ERR", "WARN", "PASS RATE", "DIFFICULTY")]
    for r in reports:
        c = r.counts()
        pr = "-" if r.pass_rate is None else f"{r.pass_rate:.0%}"
        rows.append((r.task.id, r.task.domain, r.verdict, str(c["error"]), str(c["warning"]), pr, r.difficulty))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)) for row in rows]
    tally = {v: sum(r.verdict == v for r in reports) for v in VERDICT_ORDER}
    lines.append("")
    lines.append(f"{len(reports)} tasks: " + ", ".join(f"{n} {v}" for v, n in tally.items()))
    return "\n".join(lines)


CSS = """
:root{--bg:#fbfaf8;--fg:#1d1d1b;--muted:#6b6b66;--line:#e4e2dc;--card:#fff;
--ship:#1f7a4d;--revise:#a86400;--reject:#b3261e;--info:#4a5a8a}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--muted:#a3a29b;--line:#34332f;--card:#1e1e1c;
--ship:#5cc28f;--revise:#e3a44a;--reject:#f08a80;--info:#9db0e8}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1060px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;margin:0}h3{font-size:14px;margin:22px 0 8px;
text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
.sub{color:var(--muted);margin:0 0 28px}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600}td.num{font-variant-numeric:tabular-nums}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px 22px;margin:22px 0}
.head{display:flex;gap:12px;align-items:center;flex-wrap:wrap}.meta{color:var(--muted);font-size:13px}
.badge{display:inline-block;font-weight:700;font-size:12px;letter-spacing:.05em;padding:2px 9px;border-radius:99px;border:1.5px solid currentColor}
.SHIP{color:var(--ship)}.REVISE{color:var(--revise)}.REJECT{color:var(--reject)}
.error{color:var(--reject)}.warning{color:var(--revise)}.info{color:var(--info)}
.sev{font-weight:700;font-size:12px;text-transform:uppercase;white-space:nowrap}
.ok{color:var(--ship)}.bad{color:var(--reject)}
details{margin-top:6px}summary{cursor:pointer;color:var(--muted)}pre{white-space:pre-wrap;background:var(--bg);
border:1px solid var(--line);border-radius:8px;padding:12px;font-size:13px}
code{font-size:13px}
"""


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.0%}"


def _task_card(r: TaskReport) -> str:
    t = r.task
    parts = [f'<section class="card" id="{escape(t.id)}">',
             f'<div class="head"><h2>{escape(t.id)}</h2><span class="badge {r.verdict}">{r.verdict}</span>'
             f'<span class="meta">{escape(t.domain)} · {len(t.rubric)} criteria · difficulty: {escape(r.difficulty)}'
             f' · pass rate {_pct(r.pass_rate)}</span></div>']
    parts.append(f"<details><summary>Prompt, reference and rubric</summary><h3>Prompt</h3><pre>{escape(t.prompt)}</pre>"
                 f"<h3>Reference answer</h3><pre>{escape(t.reference_answer)}</pre><h3>Rubric</h3><table>"
                 "<tr><th>ID</th><th>Kind</th><th>Weight</th><th>Criterion</th><th>Graded by</th></tr>"
                 + "".join(f"<tr><td><code>{escape(c.id)}</code></td><td>{c.kind}</td><td class=num>{c.weight:g}</td>"
                           f"<td>{escape(c.text)}</td><td>{escape(c.check.type) if c.check else 'judge'}</td></tr>"
                           for c in t.rubric) + "</table></details>")

    parts.append("<h3>Findings</h3>")
    if r.findings:
        order = {"error": 0, "warning": 1, "info": 2}
        parts.append("<table><tr><th>Severity</th><th>Code</th><th>Criterion</th><th>Detail</th></tr>")
        for f in sorted(r.findings, key=lambda f: order[f.severity]):
            parts.append(f'<tr><td class="sev {f.severity}">{f.severity}</td><td><code>{escape(f.code)}</code></td>'
                         f"<td>{escape(f.criterion_id or '-')}</td><td>{escape(f.message)}</td></tr>")
        parts.append("</table>")
    else:
        parts.append("<p>No issues found.</p>")

    parts.append("<h3>Probes</h3><table><tr><th>Probe</th><th>Should</th><th>Result</th><th>Score</th><th>What it tests</th></tr>")
    for p, g in r.probes:
        ok = g.passed == p.expect_pass and not g.error
        result = "error" if g.error else ("pass" if g.passed else "fail")
        parts.append(f"<tr><td><code>{escape(p.id)}</code></td><td>{'pass' if p.expect_pass else 'fail'}</td>"
                     f'<td class="{"ok" if ok else "bad"}">{result}</td><td class=num>{g.score:.2f}</td>'
                     f"<td>{escape(p.description)}</td></tr>")
    parts.append("</table>")

    if r.responses:
        parts.append("<h3>Model responses</h3><table><tr><th>Response</th><th>Source</th><th>Result</th><th>Score</th><th>Missed or triggered</th></tr>")
        for resp, g in r.responses:
            unmet = ", ".join(cid for cid, v in g.verdicts.items()
                              if (not v.met) != (t.criterion(cid).kind == "penalty"))
            result = "error" if g.error else ("pass" if g.passed else "fail")
            parts.append(f"<tr><td><code>{escape(resp.id)}</code></td><td>{escape(resp.source)}</td>"
                         f"<td>{result}</td><td class=num>{g.score:.2f}</td><td>{escape(unmet or '-')}</td></tr>")
        parts.append("</table>")

    if r.agreement:
        parts.append("<h3>Agreement with expert labels</h3><table><tr><th>Criterion</th><th>n</th><th>Agreement</th>"
                     "<th>Cohen's kappa</th><th>Graded by</th></tr>")
        for cid, a in r.agreement.items():
            parts.append(f"<tr><td><code>{escape(cid)}</code></td><td class=num>{a['n']}</td><td class=num>{a['agreement']:.0%}</td>"
                         f"<td class=num>{a['kappa']:.2f}</td><td>{escape(a['method'])}</td></tr>")
        parts.append("</table>")
    parts.append("</section>")
    return "".join(parts)


def write_html(reports: list[TaskReport], path: Path, meta: dict) -> None:
    ordered = sorted(reports, key=lambda r: (VERDICT_ORDER[r.verdict], r.task.id))
    tally = {v: sum(r.verdict == v for r in reports) for v in VERDICT_ORDER}
    summary_rows = "".join(
        f'<tr><td><a href="#{escape(r.task.id)}">{escape(r.task.id)}</a></td><td>{escape(r.task.domain)}</td>'
        f'<td><span class="badge {r.verdict}">{r.verdict}</span></td><td class=num>{r.counts()["error"]}</td>'
        f'<td class=num>{r.counts()["warning"]}</td><td class=num>{_pct(r.pass_rate)}</td><td>{escape(r.difficulty)}</td></tr>'
        for r in ordered)
    heuristic_note = ("<p class='meta'>Judge: offline heuristic (keyword overlap). Deterministic checks are exact; "
                      "findings marked as decided by the heuristic judge need a rerun with <code>--judge claude</code>.</p>"
                      if meta.get("judge") == "heuristic" else "")
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rubric Gauntlet report</title><style>{CSS}</style></head><body><main>
<h1>Rubric Gauntlet report</h1>
<p class="sub">{len(reports)} tasks · {tally['SHIP']} ship · {tally['REVISE']} revise · {tally['REJECT']} reject ·
judge <code>{escape(meta.get('judge', '?'))}</code> · {escape(meta.get('generated_at', ''))}</p>
{heuristic_note}
<section class="card"><table><tr><th>Task</th><th>Domain</th><th>Verdict</th><th>Errors</th><th>Warnings</th>
<th>Pass rate</th><th>Difficulty</th></tr>{summary_rows}</table></section>
{''.join(_task_card(r) for r in ordered)}
</main></body></html>"""
    path.write_text(doc, encoding="utf-8")


def write_all(reports: list[TaskReport], out_dir: Path, meta: dict) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), **meta}
    jp, hp = out_dir / "report.json", out_dir / "report.html"
    write_json(reports, jp, meta)
    write_html(reports, hp, meta)
    return jp, hp
