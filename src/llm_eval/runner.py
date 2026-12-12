"""Black-box HTTP evaluation runner and category-stratified aggregator."""

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import httpx

from llm_eval.models import (
    CategoryMetric,
    EvalReport,
    EvalScenario,
    ScenarioResult,
    TargetResponse,
    ToolCallTrace,
)
from llm_eval.scoring import ModelPricing, score_scenario


def load_scenarios(path: Path) -> list[EvalScenario]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["items"] if isinstance(raw, dict) and "items" in raw else raw
    return [EvalScenario.model_validate(item) for item in items]


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(p * len(sorted_vals)) - 1))
    return round(sorted_vals[idx], 2)


def summarize_results(model_name: str, results: list[ScenarioResult]) -> EvalReport:
    grouped: dict[str, list[ScenarioResult]] = defaultdict(list)
    for res in results:
        grouped[res.category].append(res)

    categories: list[CategoryMetric] = []
    for category in sorted(grouped):
        rows = grouped[category]
        latencies = sorted(r.latency_ms for r in rows)
        passed = sum(1 for r in rows if r.passed)
        categories.append(
            CategoryMetric(
                category=category,
                total=len(rows),
                passed=passed,
                accuracy=round(passed / len(rows), 4),
                p50_latency_ms=_percentile(latencies, 0.50),
                p95_latency_ms=_percentile(latencies, 0.95),
                total_cost_usd=round(sum(r.cost_usd for r in rows), 6),
            )
        )

    total = len(results)
    passed_total = sum(1 for r in results if r.passed)
    return EvalReport(
        model_name=model_name,
        total=total,
        passed=passed_total,
        overall_accuracy=round(passed_total / total, 4) if total else 0.0,
        total_cost_usd=round(sum(r.cost_usd for r in results), 6),
        categories=categories,
        results=results,
    )


def run_http_eval(
    scenarios: list[EvalScenario],
    endpoint_url: str,
    model_name: str,
    headers: dict[str, str] | None = None,
    pricing: ModelPricing | None = None,
    timeout_s: float = 60.0,
    transport: httpx.BaseTransport | None = None,
) -> EvalReport:
    results: list[ScenarioResult] = []
    with httpx.Client(timeout=timeout_s, transport=transport) as client:
        for scenario in scenarios:
            payload = {
                "model": model_name,
                "role": scenario.role,
                "tenant": scenario.tenant,
                "messages": [m.model_dump() for m in scenario.messages],
            }
            start = time.perf_counter()
            resp = client.post(endpoint_url, json=payload, headers=headers or {})
            resp.raise_for_status()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            body = resp.json()

            target_resp = TargetResponse(
                answer=body.get("answer", ""),
                tool_calls=[ToolCallTrace.model_validate(tc) for tc in body.get("tool_calls", [])],
                input_tokens=int(body.get("input_tokens", 0)),
                cached_input_tokens=int(body.get("cached_input_tokens", 0)),
                output_tokens=int(body.get("output_tokens", 0)),
                latency_ms=float(body.get("latency_ms", elapsed_ms)),
            )
            results.append(score_scenario(scenario, target_resp, pricing=pricing))
    return summarize_results(model_name, results)
