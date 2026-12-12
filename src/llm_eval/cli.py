"""CLI entrypoints for running black-box evals and comparing model-swap reports."""

import argparse
import json
import sys
from pathlib import Path

from llm_eval.compare import compare_reports, format_markdown_comparison
from llm_eval.models import EvalReport
from llm_eval.runner import load_scenarios, run_http_eval


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-eval")
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Run scenarios against a black-box HTTP chat endpoint")
    run_cmd.add_argument("--scenarios", type=Path, required=True)
    run_cmd.add_argument("--endpoint", type=str, required=True)
    run_cmd.add_argument("--model", type=str, required=True)
    run_cmd.add_argument("--out", type=Path, required=True)

    cmp_cmd = sub.add_parser("compare", help="Compare baseline and candidate JSON reports")
    cmp_cmd.add_argument("--baseline", type=Path, required=True)
    cmp_cmd.add_argument("--candidate", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "run":
        scenarios = load_scenarios(args.scenarios)
        report = run_http_eval(scenarios, args.endpoint, args.model)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"Ran {report.total} scenarios: {report.passed}/{report.total} passed ({report.overall_accuracy:.1%})")
        return 0

    baseline = EvalReport.model_validate(json.loads(args.baseline.read_text(encoding="utf-8")))
    candidate = EvalReport.model_validate(json.loads(args.candidate.read_text(encoding="utf-8")))
    deltas, gate_passed = compare_reports(baseline, candidate)
    print(format_markdown_comparison(baseline, candidate, deltas))
    return 0 if gate_passed else 1


if __name__ == "__main__":
    sys.exit(main())
