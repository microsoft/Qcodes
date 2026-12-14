from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import HistogramDataPoint, InMemoryMetricReader

from qcodes.parameters import ManualParameter, parameter_base

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


class _FakeTime:
    """Stand-in for the ``time`` module in which only sleeping advances time."""

    def __init__(self) -> None:
        self.now = 0.0

    def perf_counter(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    @staticmethod
    def time() -> float:
        return time.time()


def test_parameter_delays_are_recorded(mocker: MockerFixture) -> None:
    reader = InMemoryMetricReader()
    meter = MeterProvider(metric_readers=[reader]).get_meter("test")
    mocker.patch.object(
        parameter_base,
        "_DELAY_DURATION",
        meter.create_histogram("qcodes.parameter.delay.duration", unit="s"),
    )
    mocker.patch.object(parameter_base, "time", _FakeTime())
    # Created at t=0, which counts as its last set.
    param = ManualParameter("param")
    param.post_delay = 0.002
    param.inter_delay = 0.01

    # Sleeps 0.01 s before setting (inter) and 0.002 s after (post).
    param(1)
    # Last set 0.002 s ago: sleeps 0.008 s (inter), then 0.002 s (post).
    param(2)

    data = reader.get_metrics_data()
    assert data is not None
    points = {
        point.attributes["qcodes.parameter.delay.kind"]: point
        for resource_metrics in data.resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
        for point in metric.data.data_points
        if isinstance(point, HistogramDataPoint) and point.attributes is not None
    }
    assert points["post"].count == 2
    assert points["post"].sum == pytest.approx(0.004)
    assert points["inter"].count == 2
    assert points["inter"].sum == pytest.approx(0.018)
