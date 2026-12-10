"""Tracing and metrics.

Every interesting step (an HTTP request, triage, each model call, each tool call, a retrieval)
runs inside `span(...)`, which does three things at once:

- opens an OpenTelemetry span, exported over OTLP when OTEL_EXPORTER_OTLP_ENDPOINT is set
  (docker compose's `observability` profile runs Jaeger for this);
- records a step on the current request's timeline, which the API returns so the web UI can
  show where a turn's time went without any tracing backend;
- leaves Prometheus counters and histograms to the caller, exposed on /metrics for Grafana.
"""

import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from opentelemetry import trace
from prometheus_client import Counter, Histogram

log = logging.getLogger(__name__)
tracer = trace.get_tracer("support_copilot")

# --- Prometheus ------------------------------------------------------------------------------

HTTP_SECONDS = Histogram(
    "copilot_http_request_seconds", "HTTP request latency", ["route", "method", "status"]
)
LLM_CALLS = Counter("copilot_llm_calls_total", "Model calls", ["role", "model", "outcome"])
LLM_TOKENS = Counter("copilot_llm_tokens_total", "Model tokens", ["role", "model", "kind"])
LLM_SECONDS = Histogram(
    "copilot_llm_call_seconds",
    "Model call latency",
    ["role"],
    buckets=(0.25, 0.5, 1, 2, 4, 8, 16, 32, 64),
)
TOOL_CALLS = Counter("copilot_tool_calls_total", "Agent tool calls", ["tool", "outcome"])
TURNS = Counter("copilot_agent_turns_total", "Agent turns by final status", ["status"])
TRIAGE = Counter("copilot_triage_total", "Triage results", ["intent", "needs_human"])
APPROVALS = Counter("copilot_approvals_total", "Supervisor decisions", ["decision"])
GUARDRAIL = Counter("copilot_guardrail_events_total", "Guardrail redactions and flags", ["kind"])
RATE_LIMITED = Counter("copilot_rate_limited_total", "Requests refused by rate limits", ["scope"])
RETRIEVAL_SECONDS = Histogram("copilot_retrieval_seconds", "Hybrid search + rerank latency")

# --- Request timelines -----------------------------------------------------------------------

_timeline: ContextVar[tuple[float, list[dict]] | None] = ContextVar("timeline", default=None)


@contextmanager
def collect_steps() -> Iterator[list[dict]]:
    """Record every span finished inside this block, in order, for the API response."""
    steps: list[dict] = []
    token = _timeline.set((time.perf_counter(), steps))
    try:
        yield steps
    finally:
        _timeline.reset(token)


def _attr(value: Any) -> Any:
    return value if isinstance(value, str | bool | int | float) else str(value)


@contextmanager
def span(name: str, **attrs: Any) -> Iterator[dict]:
    """A traced step. Add attributes to the yielded dict while it runs."""
    start = time.perf_counter()
    timeline = _timeline.get()
    rec: dict = {"name": name, **{k: v for k, v in attrs.items() if v is not None}}
    with tracer.start_as_current_span(name) as otel:
        try:
            yield rec
        except BaseException as exc:
            rec["error"] = type(exc).__name__
            otel.record_exception(exc)
            otel.set_status(trace.StatusCode.ERROR)
            raise
        finally:
            rec["ms"] = round((time.perf_counter() - start) * 1000, 1)
            for k, v in rec.items():
                if k != "name" and v is not None:
                    otel.set_attribute(f"copilot.{k}", _attr(v))
            if timeline is not None:
                t0, steps = timeline
                rec["start_ms"] = round((start - t0) * 1000, 1)
                steps.append(rec)


def setup_tracing(service_name: str = "support-copilot") -> None:
    """Export spans over OTLP/HTTP when an endpoint is configured; otherwise spans stay local
    (the request timeline still works)."""
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    log.info("tracing: exporting spans to %s", os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"])


class TracedProvider:
    """Wraps a model provider so every call is a span with token counts and Prometheus metrics."""

    def __init__(self, inner: Any, role: str):
        self._inner, self.role = inner, role
        self.name, self.model = inner.name, inner.model

    def _record(self, rec: dict, turn: Any) -> None:
        rec.update(
            model=turn.model,
            input_tokens=turn.input_tokens,
            output_tokens=turn.output_tokens,
            stop=turn.stop_reason,
        )
        LLM_TOKENS.labels(self.role, turn.model, "input").inc(turn.input_tokens)
        LLM_TOKENS.labels(self.role, turn.model, "output").inc(turn.output_tokens)

    async def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        outcome = "ok"
        try:
            with span(f"llm.{self.role}", model=self.model) as rec:
                result = await getattr(self._inner, method)(*args, **kwargs)
                self._record(rec, result.turn if method == "structured" else result)
                return result
        except BaseException as exc:
            outcome = type(exc).__name__
            raise
        finally:
            LLM_CALLS.labels(self.role, self.model, outcome).inc()
            LLM_SECONDS.labels(self.role).observe(time.perf_counter() - start)

    async def complete(self, *args: Any, **kwargs: Any) -> Any:
        return await self._call("complete", *args, **kwargs)

    async def structured(self, *args: Any, **kwargs: Any) -> Any:
        return await self._call("structured", *args, **kwargs)

    async def aclose(self) -> None:
        close = getattr(self._inner, "aclose", None)
        if close:
            await close()
