from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest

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


def test_parameter_delays_are_added_to_the_current_totals(
    mocker: MockerFixture,
) -> None:
    mocker.patch.object(parameter_base, "time", _FakeTime())
    # Created at t=0, which counts as its last set.
    param = ManualParameter("param")
    param.post_delay = 0.002
    param.inter_delay = 0.01

    totals = parameter_base._DelayTotals()
    token = parameter_base._DELAY_TOTALS.set(totals)
    try:
        # Sleeps 0.01 s before setting (inter) and 0.002 s after (post).
        param(1)
        # Last set 0.002 s ago: sleeps 0.008 s (inter), then 0.002 s (post).
        param(2)
    finally:
        parameter_base._DELAY_TOTALS.reset(token)
    # Without totals in the context, delays are slept but not collected.
    param(3)

    assert totals.post.count == 2
    assert totals.post.seconds == pytest.approx(0.004)
    assert totals.inter.count == 2
    assert totals.inter.seconds == pytest.approx(0.018)
