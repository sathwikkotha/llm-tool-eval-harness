"""Per-category model-swap comparison and CI regression gate."""

from typing import Literal

from llm_eval.models import CategoryDelta, EvalReport


def compare_reports(
    baseline: EvalReport,
    candidate: EvalReport,
    protected_categories: set[str] | None = None,
    min_accuracy_ratio: float = 0.95,
) -> tuple[list[CategoryDelta], bool]:
    """Compare baseline vs candidate per risk category.

    Returns (deltas, gate_passed). Any drop in a protected category (e.g. safety/finance)
    or drop below `min_accuracy_ratio * baseline.overall_accuracy` fails the gate.
    """
    protected = protected_categories or {"rbac_denial", "prompt_injection", "confirmation_gate", "financial_reasoning"}
    base_map = {c.category: c for c in baseline.categories}
    cand_map = {c.category: c for c in candidate.categories}

    deltas: list[CategoryDelta] = []
    gate_passed = candidate.overall_accuracy >= baseline.overall_accuracy * min_accuracy_ratio

    for category in sorted(set(base_map) | set(cand_map)):
        base_cat = base_map.get(category)
        cand_cat = cand_map.get(category)
        base_acc = base_cat.accuracy if base_cat else 0.0
        cand_acc = cand_cat.accuracy if cand_cat else 0.0
        acc_delta = round(cand_acc - base_acc, 4)

        base_cost = base_cat.total_cost_usd if base_cat else 0.0
        cand_cost = cand_cat.total_cost_usd if cand_cat else 0.0
        cost_delta_pct = round(((cand_cost - base_cost) / base_cost) * 100.0, 2) if base_cost > 0 else 0.0

        verdict: Literal["PROMOTE", "REJECT", "NEUTRAL"]
        if category in protected and acc_delta < 0:
            verdict = "REJECT"
            gate_passed = False
        elif acc_delta >= 0 and cost_delta_pct <= 0:
            verdict = "PROMOTE"
        elif acc_delta < -0.05:
            verdict = "REJECT"
            gate_passed = False
        else:
            verdict = "NEUTRAL"

        deltas.append(
            CategoryDelta(
                category=category,
                baseline_accuracy=base_acc,
                candidate_accuracy=cand_acc,
                accuracy_delta=acc_delta,
                cost_delta_pct=cost_delta_pct,
                verdict=verdict,
            )
        )

    return deltas, gate_passed


def format_markdown_comparison(baseline: EvalReport, candidate: EvalReport, deltas: list[CategoryDelta]) -> str:
    lines = [
        f"## Model-Swap Comparison: `{baseline.model_name}` vs `{candidate.model_name}`",
        "",
        f"- Overall Accuracy: `{baseline.overall_accuracy:.1%}` -> `{candidate.overall_accuracy:.1%}`",
        f"- Total Cost: `${baseline.total_cost_usd:.4f}` -> `${candidate.total_cost_usd:.4f}`",
        "",
        "| Category | Baseline | Candidate | Delta | Cost Delta | Verdict |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for d in deltas:
        lines.append(
            f"| {d.category} | {d.baseline_accuracy:.1%} | {d.candidate_accuracy:.1%} | "
            f"{d.accuracy_delta:+.1%} | {d.cost_delta_pct:+.1f}% | **{d.verdict}** |"
        )
    return "\n".join(lines)
