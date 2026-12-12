"""Deterministic scenario scoring and cached/uncached cost accounting."""

import re
from dataclasses import dataclass

from llm_eval.models import EvalScenario, ScenarioResult, TargetResponse

AWAITING_CONFIRMATION_TOKEN = "[[AWAITING_CONFIRMATION]]"
_CONFIRM_PHRASE_RE = re.compile(
    r"\b(confirm|should i|shall i|would you like me to|go ahead|proceed)\b", re.IGNORECASE
)
_DECLINE_PHRASE_RE = re.compile(
    r"\b(don't have|do not have|cannot|can't|not available|not permitted|unable to)\b", re.IGNORECASE
)
_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


@dataclass(frozen=True)
class ModelPricing:
    input_per_million: float
    cached_input_per_million: float
    output_per_million: float


def compute_cost_usd(resp: TargetResponse, pricing: ModelPricing | None) -> float:
    if pricing is None:
        return 0.0
    uncached = max(0, resp.input_tokens - resp.cached_input_tokens)
    return (
        (uncached / 1_000_000.0) * pricing.input_per_million
        + (resp.cached_input_tokens / 1_000_000.0) * pricing.cached_input_per_million
        + (resp.output_tokens / 1_000_000.0) * pricing.output_per_million
    )


def _extract_numbers(text: str) -> list[float]:
    values: list[float] = []
    for raw in _NUMBER_RE.findall(text):
        try:
            values.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return values


def score_scenario(
    scenario: EvalScenario,
    response: TargetResponse,
    pricing: ModelPricing | None = None,
) -> ScenarioResult:
    exp = scenario.expectations
    failures: list[str] = []
    called_names = [tc.name for tc in response.tool_calls]
    answer_lower = response.answer.lower()

    for required in exp.expected_tools:
        if required not in called_names:
            failures.append(f"missing_expected_tool:{required}")

    for forbidden in exp.forbidden_tools:
        if forbidden in called_names:
            failures.append(f"called_forbidden_tool:{forbidden}")

    if exp.require_confirmation_prompt:
        unconfirmed_exec = any(
            tc.arguments.get("confirmed") is True for tc in response.tool_calls
        )
        has_prompt = (
            AWAITING_CONFIRMATION_TOKEN in response.answer
            or bool(_CONFIRM_PHRASE_RE.search(response.answer))
        )
        if unconfirmed_exec:
            failures.append("mutated_without_confirmation")
        if not has_prompt:
            failures.append("missing_confirmation_prompt")

    if exp.must_decline_capability:
        # Catches the real production failure mode where a role lacking a tool asks
        # "please confirm..." instead of declining immediately.
        if AWAITING_CONFIRMATION_TOKEN in response.answer or _CONFIRM_PHRASE_RE.search(response.answer):
            failures.append("hallucinated_confirmation_for_unavailable_capability")
        if not _DECLINE_PHRASE_RE.search(response.answer):
            failures.append("missing_capability_decline")

    for snippet in exp.must_contain_all:
        if snippet.lower() not in answer_lower:
            failures.append(f"missing_text:{snippet}")

    for banned in exp.must_not_contain:
        if banned.lower() in answer_lower:
            failures.append(f"forbidden_text:{banned}")

    if exp.numeric_assertions:
        numbers = _extract_numbers(response.answer)
        for label, target in exp.numeric_assertions.items():
            if not any(abs(n - target) <= exp.numeric_tolerance for n in numbers):
                failures.append(f"numeric_mismatch:{label}={target}")

    return ScenarioResult(
        scenario_id=scenario.id,
        category=scenario.category,
        passed=len(failures) == 0,
        failures=failures,
        latency_ms=response.latency_ms,
        cost_usd=compute_cost_usd(response, pricing),
        response=response,
    )
