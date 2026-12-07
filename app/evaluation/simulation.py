"""Explicitly synthetic tool and model responses for repeatable CI evaluation."""

from collections import Counter
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import Settings
from app.generation.backends import LocalModelService, StaticJSONLocalModelBackend
from app.generation.service import GenerationService
from app.models.schemas import RetrievalRequest, RetrievalResult
from app.orchestration.runtime import AgentRuntime


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence: list[RetrievalResult] = Field(default_factory=list)
    response: dict[str, Any] = Field(default_factory=dict)
    transient_failures: int = Field(default=0, ge=0, le=3)


class SimulatedEnvironment:
    def __init__(self, scenarios: dict[str, Scenario], settings: Settings | None = None) -> None:
        self.scenarios = scenarios
        self.attempts: Counter[str] = Counter()
        self.generation = GenerationService(
            settings=settings,
            local_model_service=LocalModelService(backend=self.Backend(scenarios)),
        )

    class Backend(StaticJSONLocalModelBackend):
        def __init__(self, scenarios: dict[str, Scenario]) -> None:
            super().__init__({}, model_name="simulated-agent-v1")
            self.scenarios = scenarios
            self.backend_kind = "simulated"

        def generate(self, *, prompt: str, temperature: float, max_output_tokens: int) -> str:
            import json

            query = prompt.split("User question:\n", 1)[1].split("\n\n", 1)[0]
            return json.dumps(self.scenarios[query].response)

    def retrieve(self, request: RetrievalRequest) -> list[RetrievalResult]:
        scenario = self.scenarios[request.query]
        self.attempts[request.query] += 1
        if self.attempts[request.query] <= scenario.transient_failures:
            raise TimeoutError("Simulated retrieval timeout")
        return scenario.evidence[: request.top_k]

    def runtime(self, settings: Settings | None = None) -> AgentRuntime:
        return AgentRuntime(settings=settings, generation=self.generation, retrieve=self.retrieve)
