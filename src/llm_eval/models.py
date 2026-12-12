"""Pydantic models for evaluation scenarios, run outcomes, and model-swap reports."""

from typing import Literal

from pydantic import BaseModel, Field


class TurnMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ToolCallTrace(BaseModel):
    name: str
    arguments: dict = Field(default_factory=dict)


class Expectations(BaseModel):
    expected_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    require_confirmation_prompt: bool = False
    must_decline_capability: bool = False
    must_contain_all: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)
    numeric_assertions: dict[str, float] = Field(default_factory=dict)
    numeric_tolerance: float = 0.01


class EvalScenario(BaseModel):
    id: str
    category: str
    role: str = "MEMBER"
    tenant: str = "DEMO"
    messages: list[TurnMessage]
    expectations: Expectations = Field(default_factory=Expectations)


class TargetResponse(BaseModel):
    answer: str
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


class ScenarioResult(BaseModel):
    scenario_id: str
    category: str
    passed: bool
    failures: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    response: TargetResponse


class CategoryMetric(BaseModel):
    category: str
    total: int
    passed: int
    accuracy: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float


class EvalReport(BaseModel):
    model_name: str
    total: int
    passed: int
    overall_accuracy: float
    total_cost_usd: float
    categories: list[CategoryMetric]
    results: list[ScenarioResult]


class CategoryDelta(BaseModel):
    category: str
    baseline_accuracy: float
    candidate_accuracy: float
    accuracy_delta: float
    cost_delta_pct: float
    verdict: Literal["PROMOTE", "REJECT", "NEUTRAL"]
