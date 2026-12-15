"""rubric-gauntlet: stress-test expert-written tasks and rubrics before they become training data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .claude import DEFAULT_MODEL
from .judges import ClaudeJudge, HeuristicJudge
from .pipeline import AuditConfig, audit_task, prepare_live
from .report import console_summary, write_all
from .schema import load_tasks


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rubric-gauntlet", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="audit a task file or a directory of task files")
    a.add_argument("path", help="task .json file or directory")
    a.add_argument("--out", default="out", help="output directory (default: out)")
    a.add_argument("--judge", choices=["heuristic", "claude"], default="heuristic",
                   help="grader for criteria without a deterministic check (default: heuristic, offline)")
    a.add_argument("--judge-model", default=DEFAULT_MODEL)
    a.add_argument("--candidate-model", default=DEFAULT_MODEL, help="model to sample fresh responses from")
    a.add_argument("--samples", type=int, default=0, help="fresh candidate responses per task (needs --judge claude)")
    a.add_argument("--k", type=int, default=1, help="judge samples per response, for self-consistency")
    a.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    a.add_argument("--threshold", type=float, default=0.6, help="minimum score to pass (default 0.6)")
    a.add_argument("--llm-lint", action="store_true", help="have Claude review each criterion (needs --judge claude)")
    a.add_argument("--no-decoy", action="store_true", help="skip the Claude-written confident-but-wrong probe")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--fail-on", choices=["never", "revise", "reject"], default="never",
                   help="exit 1 when any task gets this verdict or worse (for CI)")
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    tasks = load_tasks(args.path)
    cfg = AuditConfig(threshold=args.threshold, k=args.k, workers=args.workers)

    live = args.judge == "claude"
    if not live and (args.samples or args.llm_lint):
        print("--samples and --llm-lint need --judge claude", file=sys.stderr)
        return 2
    judge = ClaudeJudge(args.judge_model, args.effort) if live else HeuristicJudge()

    reports = []
    for task in tasks:
        print(f"auditing {task.id} ...", file=sys.stderr)
        extra, wrong = [], None
        if live:
            from .llm_lint import llm_lint_task
            from .probes import generate_wrong_answer

            task = prepare_live(task, judge.client, samples=args.samples, candidate_model=args.candidate_model,
                                effort=args.effort, workers=args.workers)
            if args.llm_lint:
                extra = llm_lint_task(judge.client, task, args.judge_model)
            if not args.no_decoy:
                wrong = generate_wrong_answer(judge.client, task, args.judge_model, args.effort)
        reports.append(audit_task(task, judge, cfg, extra, wrong))

    meta = {"judge": judge.name, "threshold": args.threshold, "k": args.k, "samples": args.samples}
    jp, hp = write_all(reports, Path(args.out), meta)
    print(console_summary(reports))
    print(f"\nreport: {hp.resolve()}\njson:   {jp.resolve()}")

    worst = {"REJECT": 0, "REVISE": 1, "SHIP": 2}
    limit = {"never": -1, "reject": 0, "revise": 1}[args.fail_on]
    return 1 if any(worst[r.verdict] <= limit for r in reports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
