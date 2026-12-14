"""Tests of the OpenTelemetry spans and metrics recorded by dond."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader, NumberDataPoint
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from qcodes.dataset import LinSweep, dond
from qcodes.dataset import threading as qcodes_threading
from qcodes.dataset.dond import do_nd
from qcodes.dataset.threading import ThreadPoolParamsCaller
from qcodes.instrument_drivers.mock_instruments import DummyBase
from qcodes.parameters import ManualParameter, Parameter

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

    from qcodes.dataset.experiment_container import Experiment


@pytest.fixture
def metric_reader(mocker: MockerFixture) -> InMemoryMetricReader:
    mocker.patch.object(do_nd, "_STEP_TOTALS", {})
    reader = InMemoryMetricReader()
    meter = MeterProvider(metric_readers=[reader]).get_meter("test")
    meter.create_observable_counter(
        "time", callbacks=[do_nd._observe_step_time], unit="s"
    )
    meter.create_observable_counter(
        "count", callbacks=[do_nd._observe_step_count], unit="{step}"
    )
    return reader


@pytest.fixture
def span_exporter(mocker: MockerFixture) -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    mocker.patch("qcodes.dataset.measurements.TRACER", tracer)
    mocker.patch("qcodes.dataset.threading.TRACER", tracer)
    return exporter


type _Key = tuple[tuple[str, str], ...]


def _step_points(reader: InMemoryMetricReader) -> dict[_Key, tuple[float, int]]:
    """Return the total time and count of each step, keyed by attributes."""
    data = reader.get_metrics_data()
    assert data is not None
    values: dict[str, dict[_Key, float]] = {}
    for resource_metrics in data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                for point in metric.data.data_points:
                    assert isinstance(point, NumberDataPoint)
                    assert point.attributes is not None
                    key = tuple(
                        sorted((str(k), str(v)) for k, v in point.attributes.items())
                    )
                    values.setdefault(metric.name, {})[key] = point.value
    return {
        key: (seconds, int(values["count"][key]))
        for key, seconds in values.get("time", {}).items()
    }


def _step(name: str, error: str | None = None) -> tuple[tuple[str, str], ...]:
    attributes = {"qcodes.dataset.dond.step": name}
    if error is not None:
        attributes["error.type"] = error
    return tuple(sorted(attributes.items()))


def test_dond_records_every_step(
    experiment: Experiment, metric_reader: InMemoryMetricReader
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

    points = _step_points(metric_reader)
    steps = (
        "set",
        "post_actions",
        "delay",
        "get_after_set",
        "read",
        "save",
        "break_check",
    )
    assert set(points) == {_step(step) for step in steps}
    assert all(points[_step(step)][1] == 3 for step in steps)
    assert points[_step("delay")][0] >= 3 * 0.001


def test_dond_skips_steps_with_nothing_to_do(
    experiment: Experiment, metric_reader: InMemoryMetricReader
) -> None:
    dond(
        LinSweep(ManualParameter("swept", initial_value=0.0), 0, 1, 2),
        ManualParameter("measured", initial_value=1.0),
        exp=experiment,
        do_plot=False,
        show_progress=False,
    )

    assert set(_step_points(metric_reader)) == {
        _step("set"),
        _step("read"),
        _step("save"),
    }


def test_dond_records_failed_step_with_error_type(
    experiment: Experiment, metric_reader: InMemoryMetricReader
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

    points = _step_points(metric_reader)
    assert points[_step("read", "ValueError")][1] == 1
    assert _step("read") not in points
    assert _step("save") not in points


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


def test_thread_pool_shutdown_span_waits_for_running_reads(
    span_exporter: InMemorySpanExporter,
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

    slow_instrument = DummyBase("slow_instrument")
    failing_instrument = DummyBase("failing_instrument")
    try:
        caller = ThreadPoolParamsCaller(
            Parameter("slow", instrument=slow_instrument, get_cmd=slow_read),
            Parameter("failing", instrument=failing_instrument, get_cmd=failing_read),
        )
        release = threading.Timer(0.05, finish_slow_read.set)

        def read_then_shut_down() -> None:
            with caller as call:
                try:
                    call()
                finally:
                    # The slow read finishes only after shutdown has started.
                    release.start()

        with pytest.raises(ValueError, match="read failed"):
            read_then_shut_down()
        release.join()
    finally:
        slow_instrument.close()
        failing_instrument.close()

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "qcodes.dataset.ThreadPoolParamsCaller.shutdown"
    assert span.start_time is not None and span.end_time is not None
    (finished_ns,) = slow_read_finished_ns
    assert span.start_time < finished_ns <= span.end_time
