# pyright: strict
"""
Strict type checks of the sweep and dataset API used together with dond.

The repository wide pyright configuration does not report partially unknown
types, so a public type that contains an unknown type goes unnoticed there.
Code that uses QCoDeS and is checked in strict mode does, however, fail on
such types. Strict mode in this module makes pyright report them here too.
"""

from __future__ import annotations

from typing import Any, assert_type

import numpy as np
import pytest

from qcodes.dataset import (
    AbstractSweep,
    ArraySweep,
    LinSweep,
    Measurement,
    TogetherSweep,
    dond,
)
from qcodes.parameters import ManualParameter


def test_sweep_scalar_types_are_known() -> None:
    a = ManualParameter("a", initial_value=0)
    b = ManualParameter("b", initial_value=0.0)

    from_sequence = ArraySweep(a, [1, 2, 3])
    assert_type(from_sequence, ArraySweep[Any])
    from_array = ArraySweep(b, np.linspace(0, 1, 3))
    assert_type(from_array, ArraySweep[np.float64])

    members: tuple[AbstractSweep[np.generic], ...] = TogetherSweep(
        from_sequence, from_array
    ).sweeps
    assert members == (from_sequence, from_array)


@pytest.mark.usefixtures("experiment")
def test_measured_data_types_are_known() -> None:
    a = ManualParameter("a", initial_value=0.0)
    b = ManualParameter("b", initial_value=1.0)

    measurement = Measurement()
    measurement.register_parameter(a)
    measurement.register_parameter(b, setpoints=(a,))
    with measurement.run() as datasaver:
        datasaver.add_result((a, np.zeros(2)), (b, np.ones(2)))
    data = datasaver.dataset.get_parameter_data()
    np.testing.assert_array_equal(data["b"]["b"], np.ones(2))

    datasets, _, _ = dond(LinSweep(a, 0, 1, 2), b, do_plot=False, squeeze=False)
    np.testing.assert_array_equal(
        datasets[0].get_parameter_data()["b"]["a"], np.linspace(0, 1, 2)
    )
