"""Traceability — a framework-agnostic tracing port + lightweight implementations.

Lets you follow ONE request (e.g. "grab the flip flop") end-to-end across every
stage — intent → detect → select → publish → grasp — via a shared **trace id**
and an ordered sequence of structured `TraceEvent`s.

Hexagonal fit: the core depends only on the `Tracer` port. Adapters decide where
traces go — a ROS node routes them to `rosout` / a trace topic (`FnTracer`),
unit tests capture them in memory (`ListTracer`), and production defaults to
`NullTracer` (zero overhead). No ROS, no I/O, no logging framework in here.
"""
from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass(frozen=True)
class TraceEvent:
    """One structured, ordered step in a traced operation."""

    trace_id: str          # correlates all events of a single operation
    seq: int               # monotonic order within the trace (0,1,2,...)
    t_monotonic: float     # perf_counter timestamp (seconds)
    component: str         # who emitted it, e.g. "grasp_pipeline"
    stage: str             # what step, e.g. "DETECT" / "publish_corner_xy"
    message: str = ""      # human-readable note
    data: Dict = field(default_factory=dict)  # structured payload (counts, ids, boxes)

    def format(self) -> str:
        """Compact single-line rendering for logs."""
        tail = f" {self.data}" if self.data else ""
        head = f"[{self.trace_id[:8]} #{self.seq} {self.component}/{self.stage}]"
        return f"{head} {self.message}{tail}".rstrip()


class Tracer(ABC):
    """Port: a sink for `TraceEvent`s. Adapters route them where they belong."""

    @abstractmethod
    def record(self, event: TraceEvent) -> None:
        ...


class NullTracer(Tracer):
    """Default no-op tracer (zero overhead when tracing is not wired)."""

    def record(self, event: TraceEvent) -> None:  # noqa: D401
        pass


class ListTracer(Tracer):
    """In-memory tracer — captures events for tests / introspection."""

    def __init__(self) -> None:
        self.events: "List[TraceEvent]" = []

    def record(self, event: TraceEvent) -> None:
        self.events.append(event)

    def stages(self) -> "List[str]":
        return [e.stage for e in self.events]


class FnTracer(Tracer):
    """Routes each event to an injected callable (e.g. a ROS logger)."""

    def __init__(self, sink: Callable[[TraceEvent], None]) -> None:
        self._sink = sink

    def record(self, event: TraceEvent) -> None:
        self._sink(event)


class Trace:
    """A single operation's trace: owns the trace id + monotonic sequence.

    Create one per operation (per `pick()` / per command) and call `emit()` at
    each step. It builds `TraceEvent`s and forwards them to the injected tracer.
    """

    def __init__(
        self,
        tracer: Optional[Tracer] = None,
        component: str = "",
        *,
        trace_id: Optional[str] = None,
    ) -> None:
        self._tracer = tracer or NullTracer()
        self._component = component
        self.trace_id = trace_id or uuid.uuid4().hex
        self._seq = 0

    def emit(self, stage: str, message: str = "", **data) -> TraceEvent:
        event = TraceEvent(
            trace_id=self.trace_id,
            seq=self._seq,
            t_monotonic=time.perf_counter(),
            component=self._component,
            stage=stage,
            message=message,
            data=data,
        )
        self._seq += 1
        self._tracer.record(event)
        return event

    def child(self, component: str) -> "Trace":
        """A sub-trace sharing this trace id (for a downstream component)."""
        return Trace(self._tracer, component, trace_id=self.trace_id)
