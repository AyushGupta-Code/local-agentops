"""Bounded tool execution shared by online requests and offline evaluations."""

import json
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Literal, TypeVar
from uuid import uuid4

from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.generation.service import GenerationService
from app.models.schemas import (
    GenerationRequest,
    GenerationResponse,
    OrchestrationRequest,
    QueryExecutionRequest,
    RetrievalRequest,
    RetrievalResult,
)
from app.orchestration.service import OrchestrationService
from app.retrieval.service import RetrievalService

T = TypeVar("T")


class Span(BaseModel):
    """One actual tool attempt, including failed attempts and elapsed time."""

    tool: str
    attempt: int
    latency_ms: float = Field(ge=0)
    status: Literal["ok", "error"]
    error_type: str | None = None


class AgentTrace(BaseModel):
    """Serializable trajectory; context identifiers make memory use inspectable."""

    run_id: str = Field(default_factory=lambda: uuid4().hex)
    query: str
    task_type: str = "unknown"
    status: Literal["ok", "error"] = "error"
    failure_mode: str | None = None
    backend_kind: str = "unknown"
    spans: list[Span] = Field(default_factory=list)
    context_chunk_ids: list[str] = Field(default_factory=list)
    context_document_ids: list[str] = Field(default_factory=list)
    answer: GenerationResponse | None = None
    latency_ms: float = 0


class AgentRuntime:
    """Execute a deterministic plan with per-run memory and bounded read-tool retries.

    This is a constrained agentic workflow, not a free-form autonomous planner.
    The only tools are retrieval and grounded generation; neither moves money.
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        generation: GenerationService | None = None,
        retrieve: Callable[[RetrievalRequest], list[RetrievalResult]] | None = None,
        retrieval_attempts: int = 2,
    ) -> None:
        if not 1 <= retrieval_attempts <= 3:
            raise ValueError("retrieval_attempts must be between 1 and 3")
        self.settings = settings or get_settings()
        self.generation = generation or GenerationService(settings=self.settings)
        self.retrieve = retrieve
        self.retrieval_attempts = retrieval_attempts

    def run(self, payload: QueryExecutionRequest, *, persist: bool = False) -> AgentTrace:
        trace = AgentTrace(query=payload.query, backend_kind=self.generation.backend_kind())
        started = perf_counter()

        def call(tool: str, action: Callable[[], T], attempts: int = 1) -> T:
            for attempt in range(1, attempts + 1):
                tick = perf_counter()
                try:
                    result = action()
                except Exception as exc:
                    trace.spans.append(
                        Span(
                            tool=tool,
                            attempt=attempt,
                            latency_ms=(perf_counter() - tick) * 1000,
                            status="error",
                            error_type=type(exc).__name__,
                        )
                    )
                    if attempt < attempts and isinstance(exc, (TimeoutError, ConnectionError)):
                        continue
                    raise
                trace.spans.append(
                    Span(
                        tool=tool,
                        attempt=attempt,
                        latency_ms=(perf_counter() - tick) * 1000,
                        status="ok",
                    )
                )
                return result
            raise RuntimeError("Retry budget exhausted")

        try:
            plan = call(
                "plan",
                lambda: OrchestrationService().build_plan(
                    OrchestrationRequest(user_request=payload.query)
                ),
            )
            trace.task_type = plan.classification.task_type
            retrieval = self.retrieve
            if retrieval is None:
                retrieval = RetrievalService.from_collection(
                    collection_name=payload.collection_name
                ).retrieve
            evidence = call(
                "retrieve",
                lambda: retrieval(
                    RetrievalRequest(
                        query=payload.query,
                        top_k=payload.top_k,
                        source_types=["support_ticket"]
                        if trace.task_type == "ticket_similarity"
                        else [],
                        include_archived=payload.include_archived,
                        min_score=payload.min_score,
                    )
                ),
                self.retrieval_attempts,
            )
            # Bounded, request-local working memory. No cross-user conversation storage.
            context = evidence[: self.settings.max_context_chunks]
            trace.context_chunk_ids = [hit.chunk_id for hit in context]
            trace.context_document_ids = list(dict.fromkeys(hit.document_id for hit in context))
            if not context:
                trace.failure_mode = "empty_retrieval"
            elif any(step.component == "generation" for step in plan.steps):
                if self.generation.uses_fallback_backend():
                    trace.failure_mode = "fallback_backend"
                else:
                    trace.answer = call(
                        "generate",
                        lambda: self.generation.answer(
                            GenerationRequest(
                                query=payload.query,
                            task_type=plan.classification.task_type,
                                retrieved_context=context,
                                output_instructions=payload.output_instructions,
                            )
                        ),
                    )
                    trace.status = "ok"
            else:
                trace.status = "ok"
        except Exception as exc:
            trace.failure_mode = type(exc).__name__
        trace.latency_ms = (perf_counter() - started) * 1000
        if persist:
            self.save(trace)
        return trace

    def save(self, trace: AgentTrace) -> Path:
        destination = self.settings.resolve_eval_data_path(f"agent-runs/{trace.run_id}.json")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(trace.model_dump(mode="json"), indent=2), encoding="utf-8")
        temporary.replace(destination)
        return destination
