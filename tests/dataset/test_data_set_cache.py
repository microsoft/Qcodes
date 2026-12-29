from __future__ import annotations

from math import ceil
from string import ascii_uppercase
from typing import TYPE_CHECKING, Any, Literal

import hypothesis.strategies as hst
import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import HealthCheck, given, settings

from qcodes.dataset.data_set_protocol import DataSetType
from qcodes.dataset.descriptions.detect_shapes import detect_shape_of_measurement
from qcodes.dataset.measurements import Measurement

if TYPE_CHECKING:
    from qcodes.dataset.data_set_protocol import ParameterData
    from qcodes.dataset.experiment_container import Experiment
    from qcodes.instrument_drivers.mock_instruments import (
        DummyChannelInstrument,
        DummyInstrument,
    )
    from qcodes.parameters import Parameter


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("set_shape", [True, False])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=10,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n_points=hst.integers(min_value=1, max_value=11))
def test_cache_standalone(
    experiment: Experiment,
    DMM: DummyInstrument,
    n_points: int,
    bg_writing: bool,
    channel_array_instrument: DummyChannelInstrument,
    set_shape: bool,
    in_memory_cache: bool,
) -> None:
    meas1 = Measurement()
    meas1.register_parameter(DMM.v1)

    meas_parameters1 = (
        DMM.v1,
        channel_array_instrument.A.dummy_multi_parameter,
        channel_array_instrument.A.dummy_scalar_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter_2,
        channel_array_instrument.A.dummy_array_parameter,
        channel_array_instrument.A.dummy_complex_array_parameter,
        channel_array_instrument.A.dummy_complex,
        channel_array_instrument.A.dummy_parameter_with_setpoints,
        channel_array_instrument.A.dummy_parameter_with_setpoints_complex,
    )
    pws_shape_1 = 10
    pws_shape_2 = 3
    channel_array_instrument.A.dummy_start(0)
    channel_array_instrument.A.dummy_stop(10)
    channel_array_instrument.A.dummy_n_points(pws_shape_1)
    channel_array_instrument.A.dummy_start_2(2)
    channel_array_instrument.A.dummy_stop_2(7)
    channel_array_instrument.A.dummy_n_points_2(pws_shape_2)

    if set_shape:
        meas1.set_shapes(
            {
                DMM.v1.full_name: (n_points,),
                channel_array_instrument.A.dummy_multi_parameter.full_names[0]: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_multi_parameter.full_names[1]: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[0]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[1]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[0]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[1]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter.full_names[0]: (
                    n_points,
                    5,
                    3,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter.full_names[1]: (
                    n_points,
                    5,
                    3,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter_2.full_names[0]: (
                    n_points,
                    5,
                    3,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter_2.full_names[1]: (
                    n_points,
                    2,
                    7,
                ),
                channel_array_instrument.A.dummy_array_parameter.full_name: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_complex_array_parameter.full_name: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_complex.full_name: (n_points,),
                channel_array_instrument.A.dummy_parameter_with_setpoints.full_name: (
                    n_points,
                    pws_shape_1,
                ),
                channel_array_instrument.A.dummy_parameter_with_setpoints_complex.full_name: (
                    n_points,
                    pws_shape_1,
                ),
            }
        )

    for param in meas_parameters1:
        meas1.register_parameter(param)

    meas2 = Measurement()

    meas_parameters2 = (channel_array_instrument.A.dummy_parameter_with_setpoints_2d,)

    if set_shape:
        meas2.set_shapes(
            {meas_parameters2[0].full_name: (n_points, pws_shape_1, pws_shape_2)}
        )

    for param in meas_parameters2:
        meas2.register_parameter(param)

    with (
        meas1.run(
            write_in_background=bg_writing, in_memory_cache=in_memory_cache
        ) as datasaver1,
        meas2.run(
            write_in_background=bg_writing, in_memory_cache=in_memory_cache
        ) as datasaver2,
    ):
        dataset1 = datasaver1.dataset
        dataset2 = datasaver2.dataset
        _assert_parameter_data_is_identical(
            dataset1.get_parameter_data(), dataset1.cache.data()
        )
        _assert_parameter_data_is_identical(
            dataset2.get_parameter_data(), dataset2.cache.data()
        )
        for _ in range(n_points):
            meas_vals1 = [(param, param.get()) for param in meas_parameters1]

            datasaver1.add_result(*meas_vals1)
            datasaver1.flush_data_to_database(block=True)

            meas_vals2 = [(param, param.get()) for param in meas_parameters2]

            datasaver2.add_result(*meas_vals2)
            datasaver2.flush_data_to_database(block=True)

            _assert_parameter_data_is_identical(
                dataset1.get_parameter_data(),
                dataset1.cache.data(),
                shaped_partial=set_shape,
            )
            _assert_parameter_data_is_identical(
                dataset2.get_parameter_data(),
                dataset2.cache.data(),
                shaped_partial=set_shape,
            )
    _assert_parameter_data_is_identical(
        dataset1.get_parameter_data(), dataset1.cache.data()
    )
    if in_memory_cache is False:
        assert dataset1.cache._loaded_from_completed_ds is True
    assert dataset1.completed is True
    assert dataset1.cache.live is in_memory_cache
    _assert_parameter_data_is_identical(
        dataset2.get_parameter_data(), dataset2.cache.data()
    )
    if in_memory_cache is False:
        assert dataset2.cache._loaded_from_completed_ds is True
    assert dataset2.completed is True
    assert dataset1.cache.live is in_memory_cache


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("set_shape", [True, False])
@pytest.mark.parametrize("setpoints_type", ["text", "numeric"])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=5,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n_points=hst.integers(min_value=1, max_value=11))
def test_cache_1d(
    experiment: Experiment,
    DAC: DummyInstrument,
    DMM: DummyInstrument,
    n_points: int,
    bg_writing: bool,
    channel_array_instrument: DummyChannelInstrument,
    setpoints_type: Literal["text", "numeric"],
    set_shape: bool,
    in_memory_cache: bool,
) -> None:
    setpoints_param, setpoints_values = _prepare_setpoints_1d(
        DAC, channel_array_instrument, n_points, setpoints_type
    )

    meas1 = Measurement()

    meas1.register_parameter(setpoints_param)

    meas_parameters1 = (
        DMM.v1,
        channel_array_instrument.A.dummy_multi_parameter,
        channel_array_instrument.A.dummy_scalar_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter_2,
        channel_array_instrument.A.dummy_array_parameter,
        channel_array_instrument.A.dummy_complex_array_parameter,
        channel_array_instrument.A.dummy_complex,
        channel_array_instrument.A.dummy_parameter_with_setpoints,
        channel_array_instrument.A.dummy_parameter_with_setpoints_complex,
    )
    pws_shape_1 = 10
    pws_shape_2 = 3
    channel_array_instrument.A.dummy_start(0)
    channel_array_instrument.A.dummy_stop(10)
    channel_array_instrument.A.dummy_n_points(pws_shape_1)
    channel_array_instrument.A.dummy_start_2(2)
    channel_array_instrument.A.dummy_stop_2(7)
    channel_array_instrument.A.dummy_n_points_2(pws_shape_2)

    if set_shape:
        meas1.set_shapes(
            {
                DMM.v1.full_name: (n_points,),
                channel_array_instrument.A.dummy_multi_parameter.full_names[0]: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_multi_parameter.full_names[1]: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[0]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[1]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[0]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_scalar_multi_parameter.full_names[1]: (
                    n_points,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter.full_names[0]: (
                    n_points,
                    5,
                    3,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter.full_names[1]: (
                    n_points,
                    5,
                    3,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter_2.full_names[0]: (
                    n_points,
                    5,
                    3,
                ),
                channel_array_instrument.A.dummy_2d_multi_parameter_2.full_names[1]: (
                    n_points,
                    2,
                    7,
                ),
                channel_array_instrument.A.dummy_array_parameter.full_name: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_complex_array_parameter.full_name: (
                    n_points,
                    5,
                ),
                channel_array_instrument.A.dummy_complex.full_name: (n_points,),
                channel_array_instrument.A.dummy_parameter_with_setpoints.full_name: (
                    n_points,
                    pws_shape_1,
                ),
                channel_array_instrument.A.dummy_parameter_with_setpoints_complex.full_name: (
                    n_points,
                    pws_shape_1,
                ),
            }
        )

    for param in meas_parameters1:
        meas1.register_parameter(param, setpoints=(setpoints_param,))

    meas2 = Measurement()

    meas2.register_parameter(setpoints_param)

    meas_parameters2 = (channel_array_instrument.A.dummy_parameter_with_setpoints_2d,)

    if set_shape:
        meas2.set_shapes(
            {meas_parameters2[0].full_name: (n_points, pws_shape_1, pws_shape_2)}
        )

    for param in meas_parameters2:
        meas2.register_parameter(param, setpoints=(setpoints_param,))

    with (
        meas1.run(
            write_in_background=bg_writing, in_memory_cache=in_memory_cache
        ) as datasaver1,
        meas2.run(
            write_in_background=bg_writing, in_memory_cache=in_memory_cache
        ) as datasaver2,
    ):
        dataset1 = datasaver1.dataset
        dataset2 = datasaver2.dataset
        _assert_parameter_data_is_identical(
            dataset1.get_parameter_data(), dataset1.cache.data()
        )
        _assert_parameter_data_is_identical(
            dataset2.get_parameter_data(), dataset2.cache.data()
        )
        for v in setpoints_values:
            setpoints_param.set(v)

            meas_vals1 = [(param, param.get()) for param in meas_parameters1]

            datasaver1.add_result((setpoints_param, v), *meas_vals1)
            datasaver1.flush_data_to_database(block=True)

            meas_vals2 = [(param, param.get()) for param in meas_parameters2]

            datasaver2.add_result((setpoints_param, v), *meas_vals2)
            datasaver2.flush_data_to_database(block=True)

            _assert_parameter_data_is_identical(
                dataset1.get_parameter_data(),
                dataset1.cache.data(),
                shaped_partial=set_shape,
            )
            _assert_parameter_data_is_identical(
                dataset2.get_parameter_data(),
                dataset2.cache.data(),
                shaped_partial=set_shape,
            )
    _assert_parameter_data_is_identical(
        dataset1.get_parameter_data(), dataset1.cache.data()
    )
    if in_memory_cache is False:
        assert dataset1.cache._loaded_from_completed_ds is True
    assert dataset1.completed is True
    assert dataset1.cache.live is in_memory_cache
    _assert_parameter_data_is_identical(
        dataset2.get_parameter_data(), dataset2.cache.data()
    )
    if in_memory_cache is False:
        assert dataset2.cache._loaded_from_completed_ds is True
    assert dataset2.completed is True
    assert dataset1.cache.live is in_memory_cache


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("setpoints_type", ["text", "numeric"])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=10,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n_points=hst.integers(min_value=1, max_value=101))
def test_cache_1d_every_other_point(
    experiment: Experiment,
    DAC: DummyInstrument,
    DMM: DummyInstrument,
    n_points: int,
    bg_writing: bool,
    channel_array_instrument: DummyChannelInstrument,
    setpoints_type: Literal["text", "numeric"],
    in_memory_cache: bool,
) -> None:
    setpoints_param, setpoints_values = _prepare_setpoints_1d(
        DAC, channel_array_instrument, n_points, setpoints_type
    )

    meas = Measurement()

    meas.register_parameter(setpoints_param)

    meas_parameters = (
        DMM.v1,
        channel_array_instrument.A.temperature,
        channel_array_instrument.B.temperature,
    )
    for param in meas_parameters:
        meas.register_parameter(param, setpoints=(setpoints_param,))

    with meas.run(
        write_in_background=bg_writing, in_memory_cache=in_memory_cache
    ) as datasaver:
        dataset = datasaver.dataset
        _assert_parameter_data_is_identical(
            dataset.get_parameter_data(), dataset.cache.data()
        )
        for i, v in enumerate(setpoints_values):
            setpoints_param.set(v)

            meas_vals = [(param, param.get()) for param in meas_parameters]

            if i % 2 == 0:
                datasaver.add_result((setpoints_param, v), *meas_vals)
            else:
                datasaver.add_result((setpoints_param, v), *meas_vals[0:2])
            datasaver.flush_data_to_database(block=True)
            data = dataset.cache.data()
            assert (
                len(
                    data["dummy_channel_inst_ChanA_temperature"][
                        "dummy_channel_inst_ChanA_temperature"
                    ]
                )
                == i + 1
            )
            assert (
                len(
                    data["dummy_channel_inst_ChanB_temperature"][
                        "dummy_channel_inst_ChanB_temperature"
                    ]
                )
                == i // 2 + 1
            )
            _assert_parameter_data_is_identical(dataset.get_parameter_data(), data)
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )
    if in_memory_cache is False:
        assert dataset.cache._loaded_from_completed_ds is True
    assert dataset.completed is True
    assert dataset.cache.live is in_memory_cache
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=5,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(
    n_points_outer=hst.integers(min_value=1, max_value=11),
    n_points_inner=hst.integers(min_value=1, max_value=11),
)
def test_cache_2d(
    experiment: Experiment,
    DAC: DummyInstrument,
    DMM: DummyInstrument,
    n_points_outer: int,
    n_points_inner: int,
    bg_writing: bool,
    channel_array_instrument: DummyChannelInstrument,
    in_memory_cache: bool,
) -> None:
    meas = Measurement()

    meas.register_parameter(DAC.ch1)
    meas.register_parameter(DAC.ch2)

    meas_parameters = (
        DMM.v1,
        channel_array_instrument.A.dummy_multi_parameter,
        channel_array_instrument.A.dummy_scalar_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter_2,
        channel_array_instrument.A.dummy_array_parameter,
        channel_array_instrument.A.dummy_complex_array_parameter,
        channel_array_instrument.A.dummy_complex,
        channel_array_instrument.A.dummy_parameter_with_setpoints,
        channel_array_instrument.A.dummy_parameter_with_setpoints_complex,
    )
    channel_array_instrument.A.dummy_start(0)
    channel_array_instrument.A.dummy_stop(10)
    channel_array_instrument.A.dummy_n_points(10)
    for param in meas_parameters:
        meas.register_parameter(param, setpoints=(DAC.ch1, DAC.ch2))
    n_rows_written = 0
    with meas.run(
        write_in_background=bg_writing, in_memory_cache=in_memory_cache
    ) as datasaver:
        dataset = datasaver.dataset
        _assert_parameter_data_is_identical(
            dataset.get_parameter_data(), dataset.cache.data()
        )
        for v1 in np.linspace(-1, 1, n_points_outer):
            for v2 in np.linspace(-1, 1, n_points_inner):
                DAC.ch1.set(v1)
                DAC.ch2.set(v2)
                meas_vals = [(param, param.get()) for param in meas_parameters]

                datasaver.add_result((DAC.ch1, v1), (DAC.ch2, v2), *meas_vals)
                datasaver.flush_data_to_database(block=True)
                n_rows_written += 1
                data = dataset.cache.data()
                _assert_parameter_data_is_identical(dataset.get_parameter_data(), data)
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["numeric", "array", None])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=10,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(
    n_points_outer=hst.integers(min_value=1, max_value=11),
    n_points_inner=hst.integers(min_value=1, max_value=11),
)
def test_cache_2d_num_with_multiple_storage_types(
    experiment: Experiment,
    DAC: DummyInstrument,
    DMM: DummyInstrument,
    n_points_outer: int,
    n_points_inner: int,
    bg_writing: bool,
    storage_type: Literal["numeric", "array"] | None,
    in_memory_cache: bool,
) -> None:
    meas = Measurement()

    meas.register_parameter(DAC.ch1, paramtype=storage_type)
    meas.register_parameter(DAC.ch2, paramtype=storage_type)
    meas.register_parameter(
        DMM.v1, setpoints=(DAC.ch1, DAC.ch2), paramtype=storage_type
    )
    array_used = _array_param_used_in_tree(meas)
    n_rows_written = 0
    with meas.run(
        write_in_background=bg_writing, in_memory_cache=in_memory_cache
    ) as datasaver:
        dataset = datasaver.dataset
        _assert_parameter_data_is_identical(
            dataset.get_parameter_data(), dataset.cache.data()
        )
        for v1 in np.linspace(-1, 1, n_points_outer):
            for v2 in np.linspace(-1, 1, n_points_inner):
                DAC.ch1.set(v1)
                DAC.ch2.set(v2)
                datasaver.add_result(
                    (DAC.ch1, v1), (DAC.ch2, v2), (DMM.v1, DMM.v1.get())
                )
                datasaver.flush_data_to_database(block=True)
                n_rows_written += 1
                data = dataset.cache.data()
                if array_used:
                    shape: tuple[int, ...] = (n_rows_written, 1)
                else:
                    shape = (n_rows_written,)
                assert data[DMM.v1.full_name][DMM.v1.full_name].shape == shape
                assert data[DMM.v1.full_name][DAC.ch1.full_name].shape == shape
                _assert_parameter_data_is_identical(dataset.get_parameter_data(), data)
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["numeric", "array", None])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=10,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n_points=hst.integers(min_value=1, max_value=21))
def test_cache_1d_array_in_1d(
    experiment: Experiment,
    DAC: DummyInstrument,
    channel_array_instrument: DummyChannelInstrument,
    n_points: int,
    bg_writing: bool,
    storage_type: Literal["numeric", "array"] | None,
    in_memory_cache: bool,
) -> None:
    param = channel_array_instrument.A.dummy_array_parameter
    meas = Measurement()
    meas.register_parameter(DAC.ch1, paramtype=storage_type)
    meas.register_parameter(param, setpoints=(DAC.ch1,), paramtype=storage_type)
    array_used = _array_param_used_in_tree(meas)

    setpoint_name = "_".join((param.instrument.full_name, param.setpoint_names[0]))

    with meas.run(
        write_in_background=bg_writing, in_memory_cache=in_memory_cache
    ) as datasaver:
        dataset = datasaver.dataset
        for i, v1 in enumerate(np.linspace(-1, 1, n_points)):
            datasaver.add_result((DAC.ch1, v1), (param, param.get()))
            datasaver.flush_data_to_database(block=True)
            data = dataset.cache.data()
            n_rows_written = i + 1
            if array_used:
                shape: tuple[int, ...] = (n_rows_written, param.shape[0])
            else:
                shape = (n_rows_written * param.shape[0],)
            assert data[param.full_name][DAC.ch1.full_name].shape == shape
            assert data[param.full_name][setpoint_name].shape == shape
            assert data[param.full_name][param.full_name].shape == shape
            _assert_parameter_data_is_identical(dataset.get_parameter_data(), data)
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["numeric", "array", None])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=10,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n_points=hst.integers(min_value=1, max_value=21))
def test_cache_multiparam_in_1d(
    experiment: Experiment,
    DAC: DummyInstrument,
    channel_array_instrument: DummyChannelInstrument,
    n_points: int,
    bg_writing: bool,
    storage_type: Literal["numeric", "array"] | None,
    in_memory_cache: bool,
) -> None:
    param = channel_array_instrument.A.dummy_2d_multi_parameter
    meas = Measurement()
    meas.register_parameter(DAC.ch1, paramtype=storage_type)
    meas.register_parameter(param, setpoints=(DAC.ch1,), paramtype=storage_type)
    array_used = _array_param_used_in_tree(meas)

    with meas.run(
        write_in_background=bg_writing, in_memory_cache=in_memory_cache
    ) as datasaver:
        dataset = datasaver.dataset
        for i, v1 in enumerate(np.linspace(-1, 1, n_points)):
            datasaver.add_result((DAC.ch1, v1), (param, param.get()))
            datasaver.flush_data_to_database(block=True)
            data = dataset.cache.data()
            n_rows_written = i + 1
            for j, subparam in enumerate(param.full_names):
                if array_used:
                    expected_shape = (n_rows_written,) + param.shapes[j]
                else:
                    expected_shape = (n_rows_written * np.prod(param.shapes[j]),)
                assert data[subparam][subparam].shape == expected_shape
                assert data[subparam][DAC.ch1.full_name].shape == expected_shape
                for setpoint_name in param.setpoint_full_names[j]:
                    assert data[subparam][setpoint_name].shape == expected_shape
            _assert_parameter_data_is_identical(dataset.get_parameter_data(), data)
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("storage_type", ["array", None])
@pytest.mark.parametrize("outer_param_type", ["numeric", "text"])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=10,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n_points=hst.integers(min_value=1, max_value=21))
def test_cache_complex_array_param_in_1d(
    experiment: Experiment,
    DAC: DummyInstrument,
    channel_array_instrument: DummyChannelInstrument,
    n_points: int,
    bg_writing: bool,
    storage_type: Literal["array"] | None,
    outer_param_type: Literal["numeric", "text"],
    in_memory_cache: bool,
) -> None:
    param = channel_array_instrument.A.dummy_complex_array_parameter
    meas = Measurement()
    if outer_param_type == "numeric":
        outer_param = DAC.ch1
        outer_setpoints: npt.NDArray | list[str] = np.linspace(-1, 1, n_points)
        outer_storage_type = storage_type
    else:
        outer_param = channel_array_instrument.A.dummy_text
        outer_setpoints = ["A", "B", "C", "D"]
        outer_storage_type = "text"
    meas.register_parameter(outer_param, paramtype=outer_storage_type)
    meas.register_parameter(param, setpoints=(outer_param,), paramtype=storage_type)
    array_used = _array_param_used_in_tree(meas)
    with meas.run(
        write_in_background=bg_writing, in_memory_cache=in_memory_cache
    ) as datasaver:
        dataset = datasaver.dataset
        for i, v1 in enumerate(outer_setpoints):
            datasaver.add_result((outer_param, v1), (param, param.get()))
            datasaver.flush_data_to_database(block=True)
            data = dataset.cache.data()
            n_rows_written = i + 1

            if array_used:
                expected_shape = (n_rows_written, *param.shape)
            else:
                expected_shape = n_rows_written * np.prod(param.shape)
            assert data[param.full_name][param.full_name].shape == expected_shape
            assert data[param.full_name][outer_param.full_name].shape == expected_shape
            for setpoint_name in param.setpoint_full_names:
                assert data[param.full_name][setpoint_name].shape == expected_shape
            _assert_parameter_data_is_identical(dataset.get_parameter_data(), data)
    _assert_parameter_data_is_identical(
        dataset.get_parameter_data(), dataset.cache.data()
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("setpoints_type", ["text", "numeric"])
@pytest.mark.parametrize("in_memory_cache", [True, False])
@settings(
    deadline=None,
    max_examples=10,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(n_points=hst.integers(min_value=1, max_value=11))
def test_cache_1d_shape(
    experiment: Experiment,
    DAC: DummyInstrument,
    DMM: DummyInstrument,
    n_points: int,
    bg_writing: bool,
    channel_array_instrument: DummyChannelInstrument,
    setpoints_type: Literal["text", "numeric"],
    in_memory_cache: bool,
) -> None:
    setpoints_param, setpoints_values = _prepare_setpoints_1d(
        DAC, channel_array_instrument, n_points, setpoints_type
    )

    meas = Measurement()

    meas.register_parameter(setpoints_param)

    meas_parameters = (
        DMM.v1,
        channel_array_instrument.A.dummy_multi_parameter,
        channel_array_instrument.A.dummy_scalar_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter_2,
        channel_array_instrument.A.dummy_array_parameter,
        channel_array_instrument.A.dummy_complex_array_parameter,
        channel_array_instrument.A.dummy_complex,
        channel_array_instrument.A.dummy_parameter_with_setpoints,
        channel_array_instrument.A.dummy_parameter_with_setpoints_complex,
    )
    pws_n_points = 10
    channel_array_instrument.A.dummy_start(0)
    channel_array_instrument.A.dummy_stop(10)
    channel_array_instrument.A.dummy_n_points(pws_n_points)

    expected_shapes = {
        "dummy_dmm_v1": (n_points,),
        "dummy_channel_inst_ChanA_multi_setpoint_param_this": (n_points, 5),
        "dummy_channel_inst_ChanA_multi_setpoint_param_that": (n_points, 5),
        "dummy_channel_inst_ChanA_thisparam": (n_points,),
        "dummy_channel_inst_ChanA_thatparam": (n_points,),
        "dummy_channel_inst_ChanA_this": (n_points, 5, 3),
        "dummy_channel_inst_ChanA_that": (n_points, 5, 3),
        "dummy_channel_inst_ChanA_this_5_3": (n_points, 5, 3),
        "dummy_channel_inst_ChanA_this_2_7": (n_points, 2, 7),
        "dummy_channel_inst_ChanA_dummy_array_parameter": (n_points, 5),
        "dummy_channel_inst_ChanA_dummy_complex_array_parameter": (n_points, 5),
        "dummy_channel_inst_ChanA_dummy_complex": (n_points,),
        "dummy_channel_inst_ChanA_dummy_parameter_with_setpoints": (
            n_points,
            pws_n_points,
        ),
        "dummy_channel_inst_ChanA_dummy_parameter_with_setpoints_complex": (
            n_points,
            pws_n_points,
        ),
    }

    for param in meas_parameters:
        meas.register_parameter(param, setpoints=(setpoints_param,))
    meas.set_shapes(detect_shape_of_measurement(meas_parameters, (n_points,)))
    n_points_measured = 0
    with meas.run(
        write_in_background=bg_writing, in_memory_cache=in_memory_cache
    ) as datasaver:
        dataset = datasaver.dataset
        _assert_parameter_data_is_identical(
            dataset.get_parameter_data(), dataset.cache.data()
        )
        for v in setpoints_values:
            n_points_measured += 1
            setpoints_param.set(v)

            meas_vals = [(param, param.get()) for param in meas_parameters]

            datasaver.add_result((setpoints_param, v), *meas_vals)
            datasaver.flush_data_to_database(block=True)
            cache_data_trees = dataset.cache.data()
            param_data_trees = dataset.get_parameter_data()
            _assert_partial_cache_is_as_expected(
                cache_data_trees,
                expected_shapes,
                n_points_measured,
                param_data_trees,
                cache_correct=True,
            )
    cache_data_trees = dataset.cache.data()
    param_data_trees = dataset.get_parameter_data()

    _assert_completed_cache_is_as_expected(
        cache_data_trees, param_data_trees, flatten=False
    )


@pytest.mark.parametrize("bg_writing", [True, False])
@pytest.mark.parametrize("cache_size", ["too_large", "correct", "too_small"])
@settings(
    deadline=None,
    max_examples=5,
    suppress_health_check=(HealthCheck.function_scoped_fixture,),
)
@given(
    n_points_outer=hst.integers(min_value=1, max_value=11),
    n_points_inner=hst.integers(min_value=1, max_value=11),
    pws_n_points=hst.integers(min_value=1, max_value=11),
)
def test_cache_2d_shape(
    experiment: Experiment,
    DAC: DummyInstrument,
    DMM: DummyInstrument,
    n_points_outer: int,
    n_points_inner: int,
    pws_n_points: int,
    bg_writing: bool,
    channel_array_instrument: DummyChannelInstrument,
    cache_size: Literal["too_large", "correct", "too_small"],
) -> None:
    meas = Measurement()

    meas.register_parameter(DAC.ch1)
    meas.register_parameter(DAC.ch2)

    meas_parameters = (
        DMM.v1,
        channel_array_instrument.A.dummy_multi_parameter,
        channel_array_instrument.A.dummy_scalar_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter,
        channel_array_instrument.A.dummy_2d_multi_parameter_2,
        channel_array_instrument.A.dummy_array_parameter,
        channel_array_instrument.A.dummy_complex_array_parameter,
        channel_array_instrument.A.dummy_complex,
        channel_array_instrument.A.dummy_parameter_with_setpoints,
        channel_array_instrument.A.dummy_parameter_with_setpoints_complex,
    )

    channel_array_instrument.A.dummy_start(0)
    channel_array_instrument.A.dummy_stop(10)
    channel_array_instrument.A.dummy_n_points(pws_n_points)
    for param in meas_parameters:
        meas.register_parameter(param, setpoints=(DAC.ch1, DAC.ch2))

    if cache_size == "too_small":
        meas.set_shapes(
            detect_shape_of_measurement(
                meas_parameters, (ceil(n_points_outer / 2), n_points_inner)
            )
        )
    elif cache_size == "too_large":
        meas.set_shapes(
            detect_shape_of_measurement(
                meas_parameters, (n_points_outer * 2, n_points_inner)
            )
        )
    else:
        meas.set_shapes(
            detect_shape_of_measurement(
                meas_parameters, (n_points_outer, n_points_inner)
            )
        )

    expected_shapes = {
        "dummy_dmm_v1": (n_points_outer, n_points_inner),
        "dummy_channel_inst_ChanA_multi_setpoint_param_this": (
            n_points_outer,
            n_points_inner,
            5,
        ),
        "dummy_channel_inst_ChanA_multi_setpoint_param_that": (
            n_points_outer,
            n_points_inner,
            5,
        ),
        "dummy_channel_inst_ChanA_thisparam": (n_points_outer, n_points_inner),
        "dummy_channel_inst_ChanA_thatparam": (n_points_outer, n_points_inner),
        "dummy_channel_inst_ChanA_this": (n_points_outer, n_points_inner, 5, 3),
        "dummy_channel_inst_ChanA_that": (n_points_outer, n_points_inner, 5, 3),
        "dummy_channel_inst_ChanA_this_5_3": (n_points_outer, n_points_inner, 5, 3),
        "dummy_channel_inst_ChanA_this_2_7": (n_points_outer, n_points_inner, 2, 7),
        "dummy_channel_inst_ChanA_dummy_array_parameter": (
            n_points_outer,
            n_points_inner,
            5,
        ),
        "dummy_channel_inst_ChanA_dummy_complex_array_parameter": (
            n_points_outer,
            n_points_inner,
            5,
        ),
        "dummy_channel_inst_ChanA_dummy_complex": (n_points_outer, n_points_inner),
        "dummy_channel_inst_ChanA_dummy_parameter_with_setpoints": (
            n_points_outer,
            n_points_inner,
            pws_n_points,
        ),
        "dummy_channel_inst_ChanA_dummy_parameter_with_setpoints_complex": (
            n_points_outer,
            n_points_inner,
            pws_n_points,
        ),
    }

    if cache_size == "correct":
        assert meas._shapes == expected_shapes

    with meas.run(write_in_background=bg_writing) as datasaver:
        dataset = datasaver.dataset
        # Check that parameter data and cache data are indential for empty datasets
        _assert_parameter_data_is_identical(
            dataset.get_parameter_data(), dataset.cache.data()
        )
        n_points_measured = 0
        for v1 in np.linspace(-1, 1, n_points_outer):
            for v2 in np.linspace(-1, 1, n_points_inner):
                n_points_measured += 1
                DAC.ch1.set(v1)
                DAC.ch2.set(v2)
                meas_vals = [(param, param.get()) for param in meas_parameters]

                datasaver.add_result((DAC.ch1, v1), (DAC.ch2, v2), *meas_vals)
                datasaver.flush_data_to_database(block=True)
                param_data_trees = dataset.get_parameter_data()
                cache_data_trees = dataset.cache.data()

                _assert_partial_cache_is_as_expected(
                    cache_data_trees,
                    expected_shapes,
                    n_points_measured,
                    param_data_trees,
                    cache_size == "correct",
                )
    cache_data_trees = dataset.cache.data()
    param_data_trees = dataset.get_parameter_data()
    _assert_completed_cache_is_as_expected(
        cache_data_trees,
        param_data_trees,
        flatten=cache_size == "too_small",
        clip=cache_size == "too_large",
    )


@pytest.mark.parametrize(
    "dataset_class", [DataSetType.DataSet, DataSetType.DataSetInMem]
)
def test_cache_shape_with_separately_added_parameters(
    experiment: Experiment, dataset_class: DataSetType
) -> None:
    """
    Adding a result for one parameter must not change what the cache holds
    for the parameters that are not part of that result.
    """
    meas = Measurement()
    meas.register_custom_parameter("x")
    meas.register_custom_parameter("y")
    meas.register_custom_parameter("slow", setpoints=("x",))
    meas.register_custom_parameter("fast", setpoints=("x", "y"))
    meas.set_shapes({"slow": (3,), "fast": (3, 2)})

    with meas.run(dataset_class=dataset_class) as datasaver:
        for x in range(3):
            datasaver.add_result(("x", x), ("slow", 100.0 + x))
            for y in range(2):
                datasaver.add_result(("x", x), ("y", y), ("fast", 10.0 * x + y))

    data = datasaver.dataset.cache.data()

    assert set(data) == {"slow", "fast"}
    np.testing.assert_array_equal(data["slow"]["slow"], [100, 101, 102])
    np.testing.assert_array_equal(data["slow"]["x"], [0, 1, 2])
    np.testing.assert_array_equal(data["fast"]["fast"], [[0, 1], [10, 11], [20, 21]])
    np.testing.assert_array_equal(data["fast"]["x"], [[0, 0], [1, 1], [2, 2]])
    np.testing.assert_array_equal(data["fast"]["y"], [[0, 1], [0, 1], [0, 1]])


@pytest.mark.parametrize(
    ("paramtype", "values"),
    [("numeric", [1, 2.5]), ("complex", [1 + 1j, 2 + 2j]), ("text", ["a", "bc"])],
)
def test_cache_shape_keeps_type_of_parameter_added_later(
    experiment: Experiment, paramtype: str, values: list[Any]
) -> None:
    meas = Measurement()
    meas.register_custom_parameter("x")
    meas.register_custom_parameter("first", setpoints=("x",))
    meas.register_custom_parameter("later", setpoints=("x",), paramtype=paramtype)
    meas.set_shapes({"first": (2,), "later": (2,)})

    with meas.run() as datasaver:
        datasaver.add_result(("x", 0), ("first", 1))
        datasaver.add_result(("x", 1), ("first", 2.0))
        for x, value in enumerate(values):
            datasaver.add_result(("x", x), ("later", value))

    data = datasaver.dataset.cache.data()
    np.testing.assert_array_equal(data["first"]["first"], [1, 2])
    np.testing.assert_array_equal(data["later"]["later"], values)
    np.testing.assert_array_equal(data["later"]["x"], [0, 1])


@pytest.mark.parametrize(
    "dataset_class", [DataSetType.DataSet, DataSetType.DataSetInMem]
)
def test_cache_shape_before_all_parameters_have_results(
    experiment: Experiment, dataset_class: DataSetType
) -> None:
    meas = Measurement()
    meas.register_custom_parameter("x")
    meas.register_custom_parameter("first", setpoints=("x",))
    meas.register_custom_parameter("later", setpoints=("x",))
    meas.set_shapes({"first": (3,), "later": (3,)})

    with meas.run(dataset_class=dataset_class) as datasaver:
        for x in range(3):
            datasaver.add_result(("x", x), ("first", 1.0 + x))

        data = datasaver.dataset.cache.data()
        np.testing.assert_array_equal(data["first"]["first"], [1, 2, 3])
        np.testing.assert_array_equal(data["later"]["later"], [np.nan] * 3)


def test_cache_shape_with_inferred_parameter_missing_in_a_result(
    experiment: Experiment,
) -> None:
    meas = Measurement()
    meas.register_custom_parameter("x")
    meas.register_custom_parameter("signal", setpoints=("x",))
    meas.register_custom_parameter("inferred", basis=("signal",))
    meas.set_shapes({"signal": (3,)})

    with meas.run() as datasaver:
        datasaver.add_result(("x", 0), ("signal", 1.0), ("inferred", 10.0))
        datasaver.add_result(("x", 1), ("signal", 2.0))
        datasaver.add_result(("x", 2), ("signal", 3.0), ("inferred", 30.0))

    data = datasaver.dataset.cache.data()
    np.testing.assert_array_equal(data["signal"]["signal"], [1, 2, 3])
    np.testing.assert_array_equal(data["signal"]["inferred"], [10, np.nan, 30])


def _assert_completed_cache_is_as_expected(
    cache_data_trees: ParameterData,
    param_data_trees: ParameterData,
    flatten: bool = False,
    clip: bool = False,
) -> None:
    # there is a tiny round trip loss in accuracy
    # when serializing float types
    approx_kinds = ("f", "c")

    for outer_key, cache_data_tree in cache_data_trees.items():
        for inner_key, cache_data in cache_data_tree.items():
            if flatten:
                if cache_data.dtype.kind in approx_kinds:
                    np.testing.assert_array_almost_equal(
                        cache_data.flatten(),
                        param_data_trees[outer_key][inner_key].flatten(),
                    )
                else:
                    np.testing.assert_array_equal(
                        cache_data.flatten(),
                        param_data_trees[outer_key][inner_key].flatten(),
                    )
            elif clip:
                size = param_data_trees[outer_key][inner_key].size
                if cache_data.dtype.kind in approx_kinds:
                    np.testing.assert_array_almost_equal(
                        cache_data.ravel()[:size],
                        param_data_trees[outer_key][inner_key].ravel(),
                    )
                else:
                    np.testing.assert_array_equal(
                        cache_data.ravel()[:size],
                        param_data_trees[outer_key][inner_key].ravel(),
                    )
            elif cache_data.dtype.kind in approx_kinds:
                np.testing.assert_array_almost_equal(
                    cache_data, param_data_trees[outer_key][inner_key]
                )
            else:
                np.testing.assert_array_equal(
                    cache_data, param_data_trees[outer_key][inner_key]
                )


def _assert_partial_cache_is_as_expected(
    cache_data_trees: ParameterData,
    expected_shapes: dict[str, tuple[int, ...]],
    n_points_measured: int,
    param_data_trees: ParameterData,
    cache_correct: bool = True,
) -> None:
    assert sorted(cache_data_trees.keys()) == sorted(expected_shapes.keys())
    # there is a tiny round trip loss in accuracy
    # when serializing float types
    approx_kinds = ("f", "c")

    for outer_key, cache_data_tree in cache_data_trees.items():
        exshape = expected_shapes[outer_key]
        if len(exshape) > 2:
            array_shape = np.prod(exshape[2:])
        else:
            array_shape = 1

        for inner_key, cache_data in cache_data_tree.items():
            if cache_correct:
                assert cache_data.shape == exshape
            if cache_data.dtype.kind in approx_kinds:
                np.testing.assert_array_almost_equal(
                    cache_data.ravel()[: n_points_measured * array_shape],
                    param_data_trees[outer_key][inner_key].ravel()[
                        : n_points_measured * array_shape
                    ],
                )
            else:
                np.testing.assert_array_equal(
                    cache_data.ravel()[: n_points_measured * array_shape],
                    param_data_trees[outer_key][inner_key].ravel()[
                        : n_points_measured * array_shape
                    ],
                )


def _assert_parameter_data_is_identical(
    expected: dict[str, dict[str, np.ndarray]],
    actual: dict[str, dict[str, np.ndarray]],
    shaped_partial: bool = False,
) -> None:
    assert expected.keys() == actual.keys()
    # there is a tiny round trip loss in accuracy
    # when serializing float types
    approx_kinds = ("f", "c")

    for outer_key, outer_val in expected.items():
        expected_inner = outer_val
        actual_inner = actual[outer_key]
        assert expected_inner.keys() == actual_inner.keys()
        for inner_key in expected_inner:
            expected_np_array = expected_inner[inner_key]
            actual_np_array = actual_inner[inner_key]
            if shaped_partial:
                if len(expected_np_array.shape) > 1:
                    assert expected_np_array.shape[1:] == actual_np_array.shape[1:]
                if expected_np_array.dtype.kind in approx_kinds:
                    np.testing.assert_array_almost_equal(
                        expected_np_array.ravel(),
                        actual_np_array.ravel()[: expected_np_array.size],
                    )
                else:
                    np.testing.assert_array_equal(
                        expected_np_array.ravel(),
                        actual_np_array.ravel()[: expected_np_array.size],
                    )
            elif expected_np_array.dtype.kind in approx_kinds:
                np.testing.assert_array_almost_equal(
                    expected_np_array.ravel(), actual_np_array.ravel()
                )
            else:
                np.testing.assert_array_equal(
                    expected_np_array.ravel(), actual_np_array.ravel()
                )


def _array_param_used_in_tree(measurement: Measurement) -> bool:
    found_array = False
    for paramspecbase in measurement.parameters.values():
        if paramspecbase.type == "array":
            found_array = True
    return found_array


def _prepare_setpoints_1d(
    DAC: DummyInstrument,
    channel_array_instrument: DummyChannelInstrument,
    n_points: int,
    setpoints_type: Literal["numeric", "text"],
) -> tuple[Parameter[Any], npt.NDArray[np.float64] | list[str]]:
    # The parameter is either numeric or text, matching the type of the returned
    # values. A union of the two parameter types would not allow calling ``set``
    # with the values since the type checker cannot relate the two return values.
    if setpoints_type == "numeric":
        setpoints_param = DAC.ch1
        setpoints_values = np.linspace(-1, 1, n_points)
    else:
        setpoints_param = channel_array_instrument.A.dummy_text
        setpoints_values = [
            j * (i + 1) for i, j in enumerate(ascii_uppercase * (n_points // 26 + 1))
        ][0:n_points]
    return setpoints_param, setpoints_values
