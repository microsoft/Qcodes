"""
Test module for snapshots of instruments and parameters
"""

from functools import partial
from typing import TYPE_CHECKING

import pytest
from pytest import FixtureRequest

from qcodes.instrument import (
    ChannelList,
    ChannelTuple,
    Instrument,
    InstrumentBase,
    InstrumentModule,
)
from qcodes.instrument_drivers.mock_instruments import SnapShotTestInstrument
from qcodes.station import Station

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.mark.parametrize(
    "params,params_to_skip",
    [
        (["v1", "v2", "v3", "v4"], ["v1"]),
        (["v1", "v2", "v3", "v4"], ["v2"]),
        (["v1", "v2", "v3", "v4"], ["v3"]),
        (["v1", "v2", "v3", "v4"], ["v4"]),
        (["v1", "v2", "v3", "v4"], []),
    ],
)
def test_snapshot_skip_params_update(
    request: FixtureRequest, params: list[str], params_to_skip: list[str]
) -> None:
    """
    Test that params_to_skip_update works as expected, in particular that only
    the parameters given by that variable are skipped.

    This test does not directly call snapshot_base, because this is the way a
    driver will work "in the wild"; the params_to_skip update are baked into
    the driver (in this case passed to the constructor) and the driver only
    calls :meth:`snapshot`
    """

    inst = SnapShotTestInstrument(
        "snapshot_inst_1", params=params, params_to_skip=params_to_skip
    )
    request.addfinalizer(inst.close)

    assert list(inst._get_calls.values()) == [0, 0, 0, 0]

    inst.snapshot(update="Never")

    assert list(inst._get_calls.values()) == [0, 0, 0, 0]

    inst.snapshot(update="All")

    expected_list = [1, 1, 1, 1]
    if params_to_skip:
        expected_list[params.index(params_to_skip[0])] = 0

    assert list(inst._get_calls.values()) == expected_list


@pytest.mark.parametrize(
    "params,params_to_exclude",
    [
        (["v1", "v2", "v3", "v4"], ["v1"]),
        (["v1", "v2", "v3", "v4"], ["v2"]),
        (["v1", "v2", "v3", "v4"], ["v3"]),
        (["v1", "v2", "v3", "v4"], ["v4"]),
        (["v1", "v2", "v3", "v4"], ["v1", "v2"]),
        (["v1", "v2", "v3", "v4"], []),
    ],
)
def test_snapshot_exclude_params(
    request: FixtureRequest, params: list[str], params_to_exclude: list[str]
) -> None:
    """
    Test that params_to_exclude works as expected, in particular that only
    the parameters given by that variable are excluded from the snapshot.
    This test does not directly call snapshot_base, because this is the way a
    driver will work "in the wild"; the params_to_exclude update are baked into
    the driver (in this case passed to the constructor) and the driver only
    calls :meth:`snapshot`
    """

    inst = SnapShotTestInstrument("snapshot_inst_2", params=params, params_to_skip=[])
    request.addfinalizer(inst.close)

    params.insert(0, "IDN")  # Is added by default to a instrument

    for param_exl in params_to_exclude:
        inst.parameters[param_exl].snapshot_exclude = True

    snap = inst.snapshot()
    snap_params = [x for x in snap["parameters"]]
    params = [x for x in params if x not in params_to_exclude]

    assert all(elem not in snap_params for elem in params_to_exclude), (
        f"Parameter(s) is not excluded from the snapshot. expected: "
        f"{params}, actual: {snap_params}"
    )

    assert snap_params == params, (
        f"Snapshot does not contain the expected "
        f"parameters expected: {params}, actual: {snap_params}"
    )


class _ModeInstrument(Instrument):
    """
    An instrument with a module per mode, each a submodule and also held by
    a channel list, that records the queries it gets.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.queries: list[str] = []
        self.voltage = self.add_submodule("voltage", self._make_module("voltage"))
        self.current = self.add_submodule("current", self._make_module("current"))
        self.modes = self.add_submodule(
            "modes",
            ChannelTuple(self, "modes", InstrumentModule, [self.voltage, self.current]),
        )

    def _make_module(self, name: str) -> InstrumentModule:
        module = InstrumentModule(self, name)
        module.add_parameter("range", get_cmd=partial(self._get_range, name))
        return module

    def _get_range(self, name: str) -> float:
        self.queries.append(name)
        return 1.0


@pytest.fixture(name="mode_instrument")
def _make_mode_instrument() -> "Iterator[_ModeInstrument]":
    instrument = _ModeInstrument("mode_instrument")
    yield instrument
    instrument.close()


def test_snapshot_excludes_submodule(mode_instrument: _ModeInstrument) -> None:
    mode_instrument.current.snapshot_exclude = True

    snapshot = mode_instrument.snapshot(update="All")

    assert list(snapshot["submodules"]) == ["voltage", "modes"]
    assert list(snapshot["submodules"]["modes"]["channels"]) == [
        "mode_instrument_voltage"
    ]
    assert "current" not in mode_instrument.queries


def test_snapshot_exclude_of_submodule_can_be_switched(
    mode_instrument: _ModeInstrument,
) -> None:
    for active, inactive in (("voltage", "current"), ("current", "voltage")):
        mode_instrument.submodules[active].snapshot_exclude = False
        mode_instrument.submodules[inactive].snapshot_exclude = True

        mode_instrument.queries.clear()
        submodules = mode_instrument.snapshot(update="All")["submodules"]

        assert list(submodules) == [active, "modes"]
        assert submodules[active]["parameters"]["range"]["value"] == 1.0
        assert set(mode_instrument.queries) == {active}


def test_snapshot_excludes_channel_tuple(mode_instrument: _ModeInstrument) -> None:
    mode_instrument.modes.snapshot_exclude = True
    assert list(mode_instrument.snapshot()["submodules"]) == ["voltage", "current"]


def test_to_channel_tuple_keeps_snapshot_exclude(
    mode_instrument: _ModeInstrument,
) -> None:
    channels = ChannelList(mode_instrument, "channels", InstrumentModule)
    assert channels.to_channel_tuple().snapshot_exclude is False
    channels.snapshot_exclude = True
    assert channels.to_channel_tuple().snapshot_exclude is True


def test_excluded_submodule_can_be_snapshotted_itself(
    mode_instrument: _ModeInstrument,
) -> None:
    mode_instrument.current.snapshot_exclude = True
    snapshot = mode_instrument.current.snapshot(update="All")
    assert snapshot["parameters"]["range"]["value"] == 1.0


def test_print_readable_snapshot_skips_excluded_submodule(
    mode_instrument: _ModeInstrument, capsys: pytest.CaptureFixture[str]
) -> None:
    mode_instrument.current.snapshot_exclude = True

    mode_instrument.print_readable_snapshot(update="All")

    printed = capsys.readouterr().out
    assert "mode_instrument_voltage:" in printed
    assert "mode_instrument_current:" not in printed
    assert "current" not in mode_instrument.queries


def test_submodule_that_is_no_instrument_module(
    mode_instrument: _ModeInstrument, capsys: pytest.CaptureFixture[str]
) -> None:
    """An InstrumentGroup adds submodules that are no InstrumentModule"""
    device = InstrumentBase("device")
    mode_instrument.add_submodule("device", device)  # type: ignore[type-var]

    assert "device" in mode_instrument.snapshot()["submodules"]
    mode_instrument.print_readable_snapshot()
    assert "device:" in capsys.readouterr().out

    device.snapshot_exclude = True
    assert "device" not in mode_instrument.snapshot()["submodules"]


def test_station_skips_excluded_modules(mode_instrument: _ModeInstrument) -> None:
    mode_instrument.current.snapshot_exclude = True
    mode_instrument.modes.snapshot_exclude = True

    station = Station(
        mode_instrument.voltage,
        mode_instrument.current,
        mode_instrument.modes,
        default=False,
    )
    assert mode_instrument.queries == ["voltage"]

    snapshot = station.snapshot(update="All")

    assert list(snapshot["components"]) == ["mode_instrument_voltage"]
    assert "current" not in mode_instrument.queries


def test_station_skips_excluded_instrument(mode_instrument: _ModeInstrument) -> None:
    mode_instrument.snapshot_exclude = True
    station = Station(mode_instrument, default=False)
    assert station.snapshot(update="All")["instruments"] == {}
    assert mode_instrument.queries == []

    mode_instrument.snapshot_exclude = False
    assert list(station.snapshot()["instruments"]) == ["mode_instrument"]


def test_station_removes_closed_instrument_that_is_excluded(
    mode_instrument: _ModeInstrument,
) -> None:
    station = Station(mode_instrument, default=False)
    mode_instrument.snapshot_exclude = True
    mode_instrument.close()

    station.snapshot()

    assert "mode_instrument" not in station.components
