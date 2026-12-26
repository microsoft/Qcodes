from typing import TYPE_CHECKING

import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings

from qcodes.instrument_drivers.Keithley import (
    Keithley7510,
    Keithley7510DigitizeSense,
    Keithley7510Sense,
)
from qcodes.parameters import ParameterBase

if TYPE_CHECKING:
    from collections.abc import Generator

    from pytest_mock import MockerFixture


@pytest.fixture(scope="function")
def dmm_7510_driver() -> "Generator[Keithley7510, None, None]":
    inst = Keithley7510(
        "Keithley_7510_sim",
        address="GPIB::1::INSTR",
        pyvisa_sim_file="keithley_7510.yaml",
    )

    try:
        yield inst
    finally:
        inst.close()


def test_get_idn(dmm_7510_driver: Keithley7510) -> None:
    assert dmm_7510_driver.IDN() == {
        "vendor": "KEITHLEY INSTRUMENTS",
        "model": "DMM7510",
        "serial": "01234567",
        "firmware": "1.2.3a",
    }


def test_change_sense_function(dmm_7510_driver: Keithley7510) -> None:
    """
    Measurement should be the same as the sense function, e.g., only voltage
    measurement is allowed when the sense function is "voltage".
    """
    assert dmm_7510_driver.sense.function() == "voltage"
    with pytest.raises(AttributeError, match="no attribute 'current'"):
        dmm_7510_driver.sense.current()
    dmm_7510_driver.sense.function("current")
    assert dmm_7510_driver.sense.function() == "current"


def test_sense_function_reads_unquoted_and_quoted_replies(
    dmm_7510_driver: Keithley7510, mocker: "MockerFixture"
) -> None:
    # the sim answers without quotes, as firmware 1.7.18a does, until a set
    # stores the quoted name, which the driver expected before
    assert dmm_7510_driver.ask(":SENSe:FUNCtion?") == "VOLT:DC"
    assert dmm_7510_driver.sense_function() == "voltage"

    write_raw = mocker.spy(dmm_7510_driver, "write_raw")
    dmm_7510_driver.sense_function("Fresistance")
    write_raw.assert_called_once_with(':SENSe:FUNCtion "FRES"')
    assert dmm_7510_driver.ask(":SENSe:FUNCtion?") == '"FRES"'
    assert dmm_7510_driver.sense_function() == "Fresistance"


def test_sense_asks_again_after_a_cached_none(dmm_7510_driver: Keithley7510) -> None:
    dmm_7510_driver.write(":SENSe:FUNCtion NONE")
    assert dmm_7510_driver.sense_function() == "None"
    # changed without sense_function, as reset() or the front panel does
    dmm_7510_driver.write(":SENSe:FUNCtion VOLT:DC")
    assert dmm_7510_driver.sense is dmm_7510_driver.submodules["_sense_voltage"]


def test_digi_sense_function_reads_unquoted_and_quoted_replies(
    dmm_7510_driver: Keithley7510, mocker: "MockerFixture"
) -> None:
    assert dmm_7510_driver.ask(":DIGitize:FUNCtion?") == "VOLT"
    assert dmm_7510_driver.digi_sense_function() == "voltage"

    write_raw = mocker.spy(dmm_7510_driver, "write_raw")
    dmm_7510_driver.digi_sense_function("current")
    # the instrument refuses the name without quotes (error 1127)
    write_raw.assert_called_once_with(':DIGitize:FUNCtion "CURR"')
    assert dmm_7510_driver.ask(":DIGitize:FUNCtion?") == '"CURR"'
    assert dmm_7510_driver.digi_sense_function() == "current"


def test_sense_function_reads_none_while_digitizing(
    dmm_7510_driver: Keithley7510,
) -> None:
    # with a digitize function active, :SENSe:FUNCtion? answers NONE
    dmm_7510_driver.write(":SENSe:FUNCtion NONE")
    assert dmm_7510_driver.sense_function() == "None"
    with pytest.raises(AttributeError, match="digitize function is active"):
        dmm_7510_driver.sense  # noqa: B018 (the property raises)


def test_selecting_a_function_invalidates_the_other(
    dmm_7510_driver: Keithley7510,
) -> None:
    # selecting a function of one kind leaves the other: its cache is stale
    dmm_7510_driver.sense_function()
    dmm_7510_driver.digi_sense_function("current")
    assert not dmm_7510_driver.sense_function.cache.valid
    dmm_7510_driver.digi_sense_function()
    dmm_7510_driver.sense_function("voltage")
    assert not dmm_7510_driver.digi_sense_function.cache.valid


def test_a_set_callback_keeps_the_invalidation(
    dmm_7510_driver: Keithley7510,
) -> None:
    calls: list[object] = []
    measure = dmm_7510_driver.sense_function
    digitize = dmm_7510_driver.digi_sense_function
    measure.on_set_callback = lambda _, value: calls.append(value)
    digitize.on_set_callback = lambda _, value: calls.append(value)

    digitize()
    measure("voltage")
    assert not digitize.cache.valid
    measure()
    digitize("current")
    assert not measure.cache.valid
    assert calls == ["voltage", "current"]


def test_the_functions_call_the_global_set_callback(
    dmm_7510_driver: Keithley7510, monkeypatch: pytest.MonkeyPatch
) -> None:
    # it is called only for a parameter without a callback of its own
    calls: list[object] = []
    monkeypatch.setattr(
        ParameterBase,
        "global_on_set_callback",
        staticmethod(lambda _, value: calls.append(value)),
    )
    dmm_7510_driver.sense_function("current")
    dmm_7510_driver.digi_sense_function("voltage")
    assert calls == ["current", "voltage"]


def test_sense_function_none_is_refused(
    dmm_7510_driver: Keithley7510, mocker: "MockerFixture"
) -> None:
    # the instrument refuses NONE (error 2809)
    write_raw = mocker.spy(dmm_7510_driver, "write_raw")
    with pytest.raises(ValueError, match="None"):
        dmm_7510_driver.sense_function("None")
    write_raw.assert_not_called()
    assert "None" not in str(dmm_7510_driver.sense_function.vals)


def test_digi_sense_function_none_is_refused(
    dmm_7510_driver: Keithley7510, mocker: "MockerFixture"
) -> None:
    # the instrument refuses NONE (error 2835)
    write_raw = mocker.spy(dmm_7510_driver, "write_raw")
    with pytest.raises(ValueError, match="None"):
        dmm_7510_driver.digi_sense_function("None")
    write_raw.assert_not_called()


def test_digi_sense_function_reads_none(dmm_7510_driver: Keithley7510) -> None:
    dmm_7510_driver.write(":DIGitize:FUNCtion NONE")
    assert dmm_7510_driver.digi_sense_function() == "None"
    with pytest.raises(AttributeError, match="select a digitize function"):
        dmm_7510_driver.digi_sense  # noqa: B018 (the property raises)


@settings(deadline=None, suppress_health_check=(HealthCheck.function_scoped_fixture,))
@given(st.sampled_from((0.1, 1, 10, 100, 1000)), st.floats(0.01, 10))
def test_set_range_and_nplc(
    dmm_7510_driver: Keithley7510, upper_limit: float, nplc: float
) -> None:
    """
    Test the ability of setting range and nplc value for sense function.
    "Voltage" is used as an example.
    """
    dmm_7510_driver.sense.function("voltage")
    dmm_7510_driver.sense.range(upper_limit)
    assert dmm_7510_driver.sense.range() == upper_limit
    dmm_7510_driver.sense.nplc(nplc)
    assert dmm_7510_driver.sense.nplc() == nplc


def test_user_delay_is_float(dmm_7510_driver: Keithley7510) -> None:
    sense = dmm_7510_driver.sense
    sense.user_number(1)
    assert sense.user_delay() == 0.0

    sense.user_delay(0.2)
    user_delay = sense.user_delay()
    assert isinstance(user_delay, float)
    assert user_delay == 0.2


def test_user_delay_without_user_number(
    dmm_7510_driver: Keithley7510, mocker: "MockerFixture"
) -> None:
    # without a user number, the query was :DELay:USERNone? (error -113)
    sense = dmm_7510_driver.sense
    ask_raw = mocker.spy(dmm_7510_driver, "ask_raw")
    assert sense.user_number() == 1
    assert sense.user_delay() == 0.0
    ask_raw.assert_called_once_with(":SENSe:voltage:DELay:USER1?")


def test_average_count_is_int(dmm_7510_driver: Keithley7510) -> None:
    sense = dmm_7510_driver.sense
    assert sense.average_count() == 10

    sense.average_count(25)
    average_count = sense.average_count()
    assert isinstance(average_count, int)
    assert average_count == 25


@pytest.mark.parametrize("value", [25.0, np.float64(25)], ids=["float", "numpy_float"])
def test_average_count_accepts_whole_floats(
    dmm_7510_driver: Keithley7510, mocker: "MockerFixture", value: float
) -> None:
    # whole-number floats, e.g. from numpy, are accepted and sent as int
    sense = dmm_7510_driver.sense
    write_raw = mocker.spy(dmm_7510_driver, "write_raw")

    sense.average_count(value)  # pyright: ignore[reportArgumentType]

    write_raw.assert_called_once_with(":SENSe:voltage:AVERage:COUNt 25")
    assert sense.average_count() == 25


def test_average_count_rejects_non_integer(
    dmm_7510_driver: Keithley7510, mocker: "MockerFixture"
) -> None:
    write_raw = mocker.spy(dmm_7510_driver, "write_raw")

    with pytest.raises(TypeError):
        dmm_7510_driver.sense.average_count(2.5)  # pyright: ignore[reportArgumentType]
    write_raw.assert_not_called()


def test_digitize_acq_rate_is_int(dmm_7510_driver: Keithley7510) -> None:
    acq_rate = dmm_7510_driver.digi_sense.acq_rate()
    assert isinstance(acq_rate, int)
    assert acq_rate == 1_000_000


def test_digitize_count_is_int(dmm_7510_driver: Keithley7510) -> None:
    digi_sense = dmm_7510_driver.digi_sense
    assert digi_sense.count() == 10_000

    digi_sense.count(500)
    count = digi_sense.count()
    assert isinstance(count, int)
    assert count == 500


def test_buffer_elements_round_trip(dmm_7510_driver: Keithley7510) -> None:
    buffer = dmm_7510_driver.buffer("defbuffer1")
    assert dmm_7510_driver.buffer_name() == "defbuffer1"
    assert buffer.elements() == []

    elements = ["relative_time", "measurement"]
    buffer.elements(elements)
    # the SCPI names are stored, and get translates them back
    assert buffer.elements.raw_value == [
        buffer.buffer_elements[element] for element in elements
    ]
    assert buffer.elements() == elements

    with pytest.raises(ValueError):
        buffer.elements(["not_an_element"])


def test_buffer_index_and_time_parameters(dmm_7510_driver: Keithley7510) -> None:
    buffer = dmm_7510_driver.buffer("defbuffer1")
    assert buffer.data_start() == 1
    assert buffer.data_end() == 1

    buffer.data_end(10)
    n_pts = buffer.n_pts()
    assert isinstance(n_pts, int)
    assert n_pts == 10

    buffer.t_start(1)
    buffer.t_stop(2)
    t_start = buffer.t_start()
    t_stop = buffer.t_stop()
    assert isinstance(t_start, float)
    assert isinstance(t_stop, float)
    assert (t_start, t_stop) == (1.0, 2.0)


@pytest.mark.parametrize(
    ("action", "command"),
    [
        ("auto_zero_once", ":SENSe:AZERo:ONCE"),
        ("trigger_in_ext_clear", ":TRIGger:EXTernal:IN:CLEar"),
    ],
)
def test_action_methods_send_command(
    dmm_7510_driver: Keithley7510, mocker: "MockerFixture", action: str, command: str
) -> None:
    # these used to be parameters, so calling them without an argument only
    # returned the cached value and did not send anything
    write_raw = mocker.spy(dmm_7510_driver, "write_raw")
    if action == "auto_zero_once":
        dmm_7510_driver.sense.auto_zero_once()
    else:
        dmm_7510_driver.trigger_in_ext_clear()

    write_raw.assert_called_once_with(command)
    # the instrument does not reply, so the next query is unaffected
    assert dmm_7510_driver.IDN()["model"] == "DMM7510"


def test_ac_functions_send_their_scpi_headers(
    dmm_7510_driver: Keithley7510, mocker: "MockerFixture"
) -> None:
    # the keys Avoltage and Acurrent are no SCPI headers (error -113)
    ac_voltage = dmm_7510_driver.submodules["_sense_Avoltage"]
    ac_current = dmm_7510_driver.submodules["_sense_Acurrent"]
    assert isinstance(ac_voltage, Keithley7510Sense)
    assert isinstance(ac_current, Keithley7510Sense)

    ask_raw = mocker.spy(dmm_7510_driver, "ask_raw")
    assert ac_voltage.nplc() == 1
    ask_raw.assert_called_once_with(":SENSe:VOLTage:AC:NPLCycles?")
    ac_voltage.nplc(0.5)
    assert ac_voltage.nplc() == 0.5
    assert ac_current.range() == 3


def test_no_digitize_submodule_for_none(dmm_7510_driver: Keithley7510) -> None:
    digitize = [name for name in dmm_7510_driver.submodules if "digi" in name]
    assert digitize == ["_digi_sense_voltage", "_digi_sense_current"]


def test_snapshot_skips_digitize_count_and_trigger(
    dmm_7510_driver: Keithley7510, mocker: "MockerFixture"
) -> None:
    # both are refused while a measure function is active (error 2800)
    digi_sense = dmm_7510_driver.submodules["_digi_sense_voltage"]
    assert isinstance(digi_sense, Keithley7510DigitizeSense)
    ask_raw = mocker.spy(dmm_7510_driver, "ask_raw")

    digi_sense.count.snapshot(update="All")
    dmm_7510_driver.digitize_trigger.snapshot(update="All")

    ask_raw.assert_not_called()
    assert digi_sense.count() == 10_000


def test_snapshot_takes_no_readings(
    dmm_7510_driver: Keithley7510, mocker: "MockerFixture"
) -> None:
    # every sense submodule's reading measured the active function
    ask_raw = mocker.spy(dmm_7510_driver, "ask_raw")
    dmm_7510_driver.snapshot(update="All")
    measures = [
        call.args[0]
        for call in ask_raw.call_args_list
        if call.args[0].startswith(":MEASure")
    ]
    assert measures == []


def test_snapshot_leaves_the_error_queue(
    dmm_7510_driver: Keithley7510, mocker: "MockerFixture"
) -> None:
    # reading :SYSTem:ERRor? removes the oldest error from the event log
    ask_raw = mocker.spy(dmm_7510_driver, "ask_raw")
    snapshot = dmm_7510_driver.system_errors.snapshot(update="All")
    ask_raw.assert_not_called()
    assert "value" not in snapshot


def test_snapshot_skips_the_buffer_setpoints(
    dmm_7510_driver: Keithley7510, caplog: pytest.LogCaptureFixture
) -> None:
    # without sources, the setpoints' get raised and the snapshot warned
    buffer = dmm_7510_driver.buffer("defbuffer1")
    snapshot = buffer.snapshot(update="All")
    assert "value" not in snapshot["parameters"]["setpoints"]
    assert "Could not update parameter: setpoints" not in caplog.text
