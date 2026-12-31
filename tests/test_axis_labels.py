import warnings

import numpy as np
import pytest

from qcodes.plotting import find_scale_and_prefix


@pytest.mark.parametrize("unit", ["V", "a.u.", ""])
@pytest.mark.parametrize("data", [np.array([np.nan, np.nan]), np.array([])])
def test_no_scaling_without_data(data: np.ndarray, unit: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert find_scale_and_prefix(data, unit) == ("", 0)


def test_missing_values_are_ignored() -> None:
    assert find_scale_and_prefix(np.array([np.nan, -2e-3]), "V") == ("m", -3)
