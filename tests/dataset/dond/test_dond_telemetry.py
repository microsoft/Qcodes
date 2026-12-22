"""Tests of the OpenTelemetry spans recorded by dond."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from qcodes.dataset import LinSweep, dond
from qcodes.dataset import threading as qcodes_threading
from qcodes.dataset.threading import ThreadPoolParamsCaller
from qcodes.instrument_drivers.mock_instruments import DummyBase
from qcodes.parameters import ManualParameter, Parameter

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from opentelemetry.context import Context
    from pytest_mock import MockerFixture

    from qcodes.dataset.experiment_container import Experiment


@pytest.fixture
def dond_span(mocker: MockerFixture) -> Iterator[ReadableSpan]:
    """A recording span that dond writes its timing attributes to.

    The real dond span comes from a decorator bound at import time to the global
    tracer provider, which tests do not configure.
    """
    span = TracerProvider().get_tracer("test").start_span("qcodes.dataset.dond")
    mocker.patch.object(trace, "get_current_span", return_value=span)
    assert isinstance(span, ReadableSpan)
    yield span
    span.end()


@pytest.fixture
def span_exporter(mocker: MockerFixture) -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    mocker.patch("qcodes.dataset.measurements.TRACER", tracer)
    mocker.patch("qcodes.dataset.threading.TRACER", tracer)
    return exporter


def _timing(span: ReadableSpan) -> dict[str, float | int]:
    """Return the timing attributes dond wrote, without their common prefix."""
    prefix = "qcodes.dataset.dond."
    return {
        key.removeprefix(prefix): value
        for key, value in (span.attributes or {}).items()
        if key.startswith(prefix) and isinstance(value, float | int)
    }


def _step_keys(*steps: str) -> set[str]:
    return {
        f"step.{step}.{field}"
        for step in steps
        for field in ("duration", "count", "error_count")
    }


def test_dond_records_every_step(
    experiment: Experiment, dond_span: ReadableSpan
) -> None:
    swept = ManualParameter("swept", initial_value=0.0)
    measured = ManualParameter("measured", initial_value=1.0)
    post_actions: list[None] = []

    dond(
        LinSweep(
            swept,
            0,
            1,
            3,
            delay=0.001,
            post_actions=[lambda: post_actions.append(None)],
            get_after_set=True,
        ),
        measured,
        exp=experiment,
        break_condition=lambda: False,
        do_plot=False,
        show_progress=False,
    )

    timing = _timing(dond_span)
    steps = (
        "set",
        "post_actions",
        "delay",
        "get_after_set",
        "read",
        "save",
        "break_check",
    )
    assert set(timing) == _step_keys(*steps)
    for step in steps:
        assert timing[f"step.{step}.count"] == 3
        assert timing[f"step.{step}.error_count"] == 0
    assert timing["step.delay.duration"] >= 3 * 0.001


def test_dond_skips_steps_with_nothing_to_do(
    experiment: Experiment, dond_span: ReadableSpan
) -> None:
    dond(
        LinSweep(ManualParameter("swept", initial_value=0.0), 0, 1, 2),
        ManualParameter("measured", initial_value=1.0),
        exp=experiment,
        do_plot=False,
        show_progress=False,
    )

    assert set(_timing(dond_span)) == _step_keys("set", "read", "save")


def test_dond_records_failed_step(
    experiment: Experiment, dond_span: ReadableSpan
) -> None:
    def fail() -> float:
        raise ValueError("not exported")

    with pytest.raises(ValueError, match="not exported"):
        dond(
            LinSweep(ManualParameter("swept", initial_value=0.0), 0, 1, 2),
            Parameter("failing", get_cmd=fail),
            exp=experiment,
            do_plot=False,
            show_progress=False,
            use_threads=False,
        )

    timing = _timing(dond_span)
    assert set(timing) == _step_keys("set", "read")
    assert timing["step.read.count"] == 1
    assert timing["step.read.error_count"] == 1


def test_dond_records_parameter_delays_of_its_own_loop(
    experiment: Experiment, dond_span: ReadableSpan
) -> None:
    swept = ManualParameter("swept", initial_value=0.0)
    swept.post_delay = 0.001
    # Outside the loop: not part of this dond's totals.
    swept(-1)

    dond(
        LinSweep(swept, 0, 1, 3),
        ManualParameter("measured", initial_value=1.0),
        exp=experiment,
        # Part of the measurement setup and teardown, not of the loop.
        enter_actions=[lambda: swept(-2)],
        exit_actions=[lambda: swept(-3)],
        do_plot=False,
        show_progress=False,
    )

    timing = _timing(dond_span)
    assert timing["parameter_delay.post.count"] == 3
    assert timing["parameter_delay.post.duration"] > 0
    assert "parameter_delay.inter.count" not in timing


def test_measurement_lifecycle_spans(
    experiment: Experiment, span_exporter: InMemorySpanExporter
) -> None:
    # dond's own span is not recorded by the test provider; with no global
    # provider it is non-recording and carries the identity of this span.
    with qcodes_threading.TRACER.start_as_current_span("caller"):
        dond(
            LinSweep(ManualParameter("swept", initial_value=0.0), 0, 1, 2),
            ManualParameter("measured", initial_value=1.0),
            exp=experiment,
            do_plot=False,
            show_progress=False,
            use_threads=True,
        )

    spans = {span.name: span for span in span_exporter.get_finished_spans()}
    caller = spans.pop("caller")
    run = spans.pop("qcodes.dataset.Measurement.run")
    setup = spans.pop("qcodes.dataset.Measurement.setup")
    enter_actions = spans.pop("qcodes.dataset.Measurement.enter_actions")
    shutdown = spans.pop("qcodes.dataset.ThreadPoolParamsCaller.shutdown")
    assert setup.parent is not None and run.context is not None
    assert setup.parent.span_id == run.context.span_id
    assert enter_actions.parent is not None and setup.context is not None
    assert enter_actions.parent.span_id == setup.context.span_id
    # The pool belongs to dond, not to the measurement that is current when
    # it shuts down.
    assert shutdown.parent is not None and caller.context is not None
    assert shutdown.parent.span_id == caller.context.span_id
    assert shutdown.end_time is not None and run.end_time is not None
    assert shutdown.end_time <= run.end_time
    assert set(spans) == {
        "qcodes.dataset.Measurement.flush",
        "qcodes.dataset.Measurement.exit_actions",
        "qcodes.dataset.Measurement.complete",
    }
    for span in spans.values():
        assert span.parent is not None
        assert span.parent.span_id == run.context.span_id


class _CallOnSpanStart(SpanProcessor):
    """Call a function when a span with the given name starts."""

    def __init__(self, name: str, callback: Callable[[], object]) -> None:
        self._name = name
        self._callback = callback

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        if span.name == self._name:
            self._callback()


def test_thread_pool_shutdown_span_waits_for_running_reads(
    mocker: MockerFixture,
) -> None:
    # Reads of different instruments run in different threads. When one read
    # fails, the other is still running while the pool shuts down.
    slow_read_started = threading.Event()
    finish_slow_read = threading.Event()
    slow_read_finished_ns: list[int] = []

    def slow_read() -> float:
        slow_read_started.set()
        assert finish_slow_read.wait(timeout=10)
        slow_read_finished_ns.append(time.time_ns())
        return 1.0

    def failing_read() -> float:
        assert slow_read_started.wait(timeout=10)
        raise ValueError("read failed")

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    # The slow read finishes only once the shutdown span has started.
    provider.add_span_processor(
        _CallOnSpanStart(
            "qcodes.dataset.ThreadPoolParamsCaller.shutdown", finish_slow_read.set
        )
    )
    mocker.patch.object(qcodes_threading, "TRACER", provider.get_tracer("test"))

    slow_instrument = DummyBase("slow_instrument")
    failing_instrument = DummyBase("failing_instrument")
    try:
        caller = ThreadPoolParamsCaller(
            Parameter("slow", instrument=slow_instrument, get_cmd=slow_read),
            Parameter("failing", instrument=failing_instrument, get_cmd=failing_read),
        )

        def read_then_shut_down() -> None:
            with caller as call:
                call()

        with pytest.raises(ValueError, match="read failed"):
            read_then_shut_down()
    finally:
        slow_instrument.close()
        failing_instrument.close()

    (span,) = exporter.get_finished_spans()
    assert span.name == "qcodes.dataset.ThreadPoolParamsCaller.shutdown"
    assert span.start_time is not None and span.end_time is not None
    (finished_ns,) = slow_read_finished_ns
    assert span.start_time <= finished_ns <= span.end_time
