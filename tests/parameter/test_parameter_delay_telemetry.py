from __future__ import annotations

from typing import TYPE_CHECKING

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import HistogramDataPoint, InMemoryMetricReader

from qcodes.parameters import ManualParameter, parameter_base

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def test_parameter_delays_are_recorded(mocker: MockerFixture) -> None:
    reader = InMemoryMetricReader()
    meter = MeterProvider(metric_readers=[reader]).get_meter("test")
    mocker.patch.object(
        parameter_base,
        "_DELAY_DURATION",
        meter.create_histogram("qcodes.parameter.delay.duration", unit="s"),
    )
    param = ManualParameter("param", initial_value=0)
    param.post_delay = 0.002
    param.inter_delay = 0.01

    param(1)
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
    assert points["post"].sum >= 2 * 0.002
    assert points["inter"].count == 2
    assert points["inter"].sum > 0
