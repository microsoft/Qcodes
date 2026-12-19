from typing import TYPE_CHECKING, Any, ClassVar, Self, TypedDict, cast

import numpy as np
import numpy.typing as npt

from qcodes.instrument import (
    InstrumentBaseKWArgs,
    InstrumentChannel,
    VisaInstrument,
    VisaInstrumentKWArgs,
)
from qcodes.parameters import (
    DelegateParameter,
    MultiParameter,
    Parameter,
    ParamRawDataType,
    create_on_off_val_mapping,
    invert_val_mapping,
)
from qcodes.validators import Arrays, Enum, Ints, Lists, Numbers, PermissiveInts

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import TracebackType
    from typing import Unpack


class DataArray7510(MultiParameter):
    """
    Data class when user selected more than one field for data output.
    """

    _data: tuple[tuple[Any, ...], ...] = ((), ())

    def __init__(
        self,
        names: "Sequence[str]",
        shapes: "Sequence[Sequence[int]]",
        setpoints: "Sequence[Sequence[Any]] | None",
        **kwargs: Any,
    ):
        super().__init__(
            name="data_array_7510",
            names=names,
            shapes=shapes,
            setpoints=setpoints,
            **kwargs,
        )
        for param_name in self.names:
            self.__dict__.update({param_name: []})

    def get_raw(self) -> tuple[ParamRawDataType, ...] | None:
        return self._data


class GeneratedSetPoints(Parameter):
    """
    A parameter that generates a setpoint array from start, stop and num points
    parameters.
    """

    def __init__(
        self,
        start: Parameter,
        stop: Parameter,
        n_points: Parameter,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self._start = start
        self._stop = stop
        self._n_points = n_points

    def get_raw(self) -> npt.NDArray:
        start = self._start()
        assert start is not None
        stop = self._stop()
        assert stop is not None
        n_points = self._n_points()
        assert n_points is not None

        return np.linspace(start, stop, n_points)


class Keithley7510Buffer(InstrumentChannel["Keithley7510"]):
    """
    Treat the reading buffer as a submodule, similar to Sense.
    """

    default_buffer: ClassVar[set[str]] = {"defbuffer1", "defbuffer2"}

    buffer_elements: ClassVar[dict[str, str]] = {
        "date": "DATE",
        "measurement_formatted": "FORMatted",
        "fractional_seconds": "FRACtional",
        "measurement": "READing",
        "relative_time": "RELative",
        "seconds": "SEConds",
        "measurement_status": "STATus",
        "time": "TIME",
        "timestamp": "TSTamp",
        "measurement_unit": "UNIT",
    }

    inverted_buffer_elements = invert_val_mapping(buffer_elements)

    def __init__(
        self,
        parent: "Keithley7510",
        name: str,
        size: int | None = None,
        style: str = "",
    ) -> None:
        super().__init__(parent, name)
        self._size = size
        self.style = style

        if self.short_name not in self.default_buffer:
            # when making a new buffer, the "size" parameter is required.
            if size is None:
                raise TypeError(
                    "buffer() missing 1 required positional argument: 'size'"
                )
            self.write(f":TRACe:MAKE '{self.short_name}', {self._size}, {self.style}")
        elif size is not None:
            # when referring to default buffer, "size" parameter is not needed.
            self.log.warning(
                f"Please use method 'size()' to resize default buffer "
                f"{self.short_name} size to {self._size}."
            )

        self.size: Parameter[int, Self] = self.add_parameter(
            "size",
            get_cmd=f":TRACe:POINts? '{self.short_name}'",
            set_cmd=f":TRACe:POINts {{}}, '{self.short_name}'",
            get_parser=int,
            docstring="The number of readings a buffer can store.",
        )
        """The number of readings a buffer can store."""

        self.number_of_readings: Parameter[int, Self] = self.add_parameter(
            "number_of_readings",
            get_cmd=f":TRACe:ACTual? '{self.short_name}'",
            get_parser=int,
            docstring="Get the number of readings in the reading buffer.",
        )
        """Get the number of readings in the reading buffer."""

        self.last_index: Parameter[int, Self] = self.add_parameter(
            "last_index",
            get_cmd=f":TRACe:ACTual:END? '{self.short_name}'",
            get_parser=int,
            docstring="Get the last index of readings in the reading buffer.",
        )
        """Get the last index of readings in the reading buffer."""

        self.first_index: Parameter[int, Self] = self.add_parameter(
            "first_index",
            get_cmd=f":TRACe:ACTual:STARt? '{self.short_name}'",
            get_parser=int,
            docstring="Get the starting index of readings in the reading buffer.",
        )
        """Get the starting index of readings in the reading buffer."""

        self.data_start: Parameter[int, Self] = self.add_parameter(
            "data_start",
            initial_value=1,
            get_cmd=None,
            set_cmd=None,
            docstring="First index of the data to be returned.",
        )
        """First index of the data to be returned."""

        self.data_end: Parameter[int, Self] = self.add_parameter(
            "data_end",
            initial_value=1,
            get_cmd=None,
            set_cmd=None,
            docstring="Last index of the data to be returned.",
        )
        """Last index of the data to be returned."""

        self.elements: Parameter[list[str], Self] = self.add_parameter(
            "elements",
            get_cmd=None,
            get_parser=self._from_scpi_to_name,
            set_cmd=None,
            set_parser=self._from_name_to_scpi,
            vals=Lists(Enum(*list(self.buffer_elements.keys()))),
            docstring="List of buffer elements to read.",
        )
        """List of buffer elements to read."""

        self.setpoints_start: DelegateParameter = self.add_parameter(
            "setpoints_start",
            label="start value for the setpoints",
            source=None,
            parameter_class=DelegateParameter,
        )
        """Parameter setpoints_start"""

        self.setpoints_stop: DelegateParameter = self.add_parameter(
            "setpoints_stop",
            label="stop value for the setpoints",
            source=None,
            parameter_class=DelegateParameter,
        )
        """Parameter setpoints_stop"""

        self.n_pts: Parameter[int, Self] = self.add_parameter(
            "n_pts", label="total n for the setpoints", get_cmd=self._get_n_pts
        )
        """Parameter n_pts"""

        self.setpoints: GeneratedSetPoints = self.add_parameter(
            "setpoints",
            parameter_class=GeneratedSetPoints,
            start=self.setpoints_start,
            stop=self.setpoints_stop,
            n_points=self.n_pts,
            vals=Arrays(shape=(self.n_pts.get_latest,)),
            # setpoints_start and setpoints_stop have no source until
            # set_setpoints() or the first data read
            snapshot_value=False,
        )
        """Parameter setpoints"""

        self.t_start: Parameter[float, Self] = self.add_parameter(
            "t_start",
            label="start time",
            unit="s",
            initial_value=0,
            get_cmd=None,
            set_cmd=None,
            set_parser=float,
        )
        """Parameter t_start"""

        self.t_stop: Parameter[float, Self] = self.add_parameter(
            "t_stop",
            label="stop time",
            unit="s",
            initial_value=1,
            get_cmd=None,
            set_cmd=None,
            set_parser=float,
        )
        """Parameter t_stop"""

        self.fill_mode: Parameter[str, Self] = self.add_parameter(
            "fill_mode",
            get_cmd=f":TRACe:FILL:MODE? '{self.short_name}'",
            set_cmd=f":TRACe:FILL:MODE {{}}, '{self.short_name}'",
            vals=Enum("CONT", "continuous", "ONCE", "once"),
            docstring="if a reading buffer is filled continuously or is filled"
            " once and stops",
        )
        """if a reading buffer is filled continuously or is filled once and stops"""

    def _from_name_to_scpi(self, element_names: list[str]) -> list[str]:
        return [self.buffer_elements[element] for element in element_names]

    def _from_scpi_to_name(self, element_scpis: list[str]) -> list[str]:
        if element_scpis is None:
            return []
        return [self.inverted_buffer_elements[element] for element in element_scpis]

    def _get_n_pts(self) -> int:
        return self.data_end() - self.data_start() + 1

    def set_setpoints(
        self, start: Parameter, stop: Parameter, label: str | None = None
    ) -> None:
        self.setpoints_start.source = start
        self.setpoints_stop.source = stop
        self.setpoints.unit = start.unit
        if label is not None:
            self.setpoints.label = label

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        value: BaseException | None,
        traceback: "TracebackType | None",
    ) -> None:
        self.delete()

    @property
    def available_elements(self) -> set[str]:
        return set(self.buffer_elements.keys())

    @property
    def n_elements(self) -> int:
        return max(1, len(self.elements()))

    @property
    def data(self) -> DataArray7510:
        return self._get_data()

    def get_last_reading(self) -> str:
        """
        This method requests the latest reading from a reading buffer.

        """
        if not self.elements():
            return self.ask(f":FETCh? '{self.short_name}'")
        fetch_elements = [self.buffer_elements[element] for element in self.elements()]
        return self.ask(f":FETCh? '{self.short_name}', {','.join(fetch_elements)}")

    def _get_data(self) -> DataArray7510:
        """
        This command returns the data in the buffer, depends on the user
        selected elements.
        """
        try:
            _ = self.setpoints()
        except NotImplementedError:
            # if the "setpionts" has not been implemented, use a time series
            # with parameters "t_start" and "t_stop":
            self.set_setpoints(self.t_start, self.t_stop)

        if self.parent.digi_sense_function() == "None":
            # when current sense is not digitize sense
            sense_function = self.parent.sense_function()
            unit = Keithley7510Sense.function_modes[sense_function]["unit"]
        else:
            # when current sense is digitize sense
            sense_function = self.parent.digi_sense_function()
            unit = Keithley7510DigitizeSense.function_modes[sense_function]["unit"]

        elements_units = {
            "date": "str",
            "measurement_formatted": "str",
            "fractional_seconds": "s",
            "measurement": unit,
            "relative_time": "s",
            "seconds": "s",
            "measurement_status": "",
            "time": "str",
            "timestamp": "str",
            "measurement_unit": "str",
        }

        if not self.elements():
            raw_data = self.ask(
                f":TRACe:DATA? "
                f"{self.data_start()}, "
                f"{self.data_end()}, "
                f"'{self.short_name}'"
            )
        else:
            elements = [self.buffer_elements[element] for element in self.elements()]
            raw_data = self.ask(
                f":TRACe:DATA? {self.data_start()}, "
                f"{self.data_end()}, "
                f"'{self.short_name}', "
                f"{','.join(elements)}"
            )

        all_data = raw_data.split(",")

        if len(self.elements()) == 0:
            elements = ["measurement"]
        else:
            elements = self.elements()
        n_elements = len(elements)

        units = tuple(elements_units[element] for element in elements)
        processed_data: dict[str, npt.NDArray] = {}
        for i, (element, unit) in enumerate(zip(elements, units)):
            if unit == "str":
                processed_data[element] = np.array(all_data[i::n_elements])
            else:
                processed_data[element] = np.array(
                    [float(v) for v in all_data[i::n_elements]]
                )

        data = DataArray7510(
            names=tuple(elements),
            shapes=((self.n_pts(),),) * n_elements,
            units=units,
            setpoints=((self.setpoints(),),) * n_elements,
            setpoint_units=((self.setpoints.unit,),) * n_elements,
            setpoint_names=((self.setpoints.label,),) * n_elements,
        )
        data._data = tuple(tuple(processed_data[element]) for element in elements)
        for i in range(len(data.names)):
            setattr(data, data.names[i], tuple(processed_data[data.names[i]]))
        return data

    def clear_buffer(self) -> None:
        """
        Clear the data in the buffer
        """
        self.write(f":TRACe:CLEar '{self.short_name}'")

    def trigger_start(self) -> None:
        """
        This method makes readings using the active measure function and
        stores them in a reading buffer.
        """
        self.write(f":TRACe:TRIGger '{self.short_name}'")

    def delete(self) -> None:
        if self.short_name not in self.default_buffer:
            self.parent.submodules.pop(f"_buffer_{self.short_name}")
            self.parent.buffer_name("defbuffer1")
            self.write(f":TRACe:DELete '{self.short_name}'")


def _unquote(reply: str) -> str:
    """
    Remove the quotes around a function name.

    Firmware 1.7.18a answers ``:SENSe:FUNCtion?`` without quotes. The driver
    expected them before, as in ``"VOLT:DC"``, and its example notebook reads
    the function that way on firmware 1.6.7d. ``function_modes`` keeps the
    quotes, which the instrument requires when the function is set.
    """
    return reply.strip().strip('"')


class _FunctionMode(TypedDict):
    name: str
    unit: str
    range_vals: Numbers | None


class Keithley7510Sense(InstrumentChannel["Keithley7510"]):
    function_modes: ClassVar[dict[str, _FunctionMode]] = {
        "voltage": {
            "name": '"VOLT:DC"',
            "unit": "V",
            "range_vals": Numbers(0.1, 1000),
        },
        "Avoltage": {
            "name": '"VOLT:AC"',
            "unit": "V",
            "range_vals": Numbers(0.1, 700),
        },
        "current": {
            "name": '"CURR:DC"',
            "unit": "V",
            "range_vals": Numbers(10e-6, 10),
        },
        "Acurrent": {
            "name": '"CURR:AC"',
            "unit": "A",
            "range_vals": Numbers(1e-3, 10),
        },
        "resistance": {
            "name": '"RES"',
            "unit": "Ohm",
            "range_vals": Numbers(10, 1e9),
        },
        "Fresistance": {
            "name": '"FRES"',
            "unit": "Ohm",
            "range_vals": Numbers(1, 1e9),
        },
    }

    # What the instrument calls a function in its commands, where that differs
    # from the driver's name for it: "Avoltage" is sent as "VOLTage:AC".
    _headers: ClassVar[dict[str, str]] = {
        "Avoltage": "VOLTage:AC",
        "Acurrent": "CURRent:AC",
    }

    def __init__(
        self,
        parent: "Keithley7510",
        name: str,
        proper_function: str,
        **kwargs: "Unpack[InstrumentBaseKWArgs]",
    ) -> None:
        """
        The sense module of the Keithley 7510 DMM, based on the sense module of
        Keithley 2450 SMU.

        All parameters and methods in this submodule should only be
        accessible to the user if
        self.parent.sense_function.get() == self._proper_function. We
        ensure this through the 'sense' property on the main driver class
        which returns the proper submodule for any given function mode.

        Args:
            parent: Parent instrument.
            name: Name of the channel.
            proper_function: This can be one of modes listed in the dictionary
                "function_modes", e.g.,  "current", "voltage", or "resistance".
                "voltage"/"current" is for DC voltage/current.
                "Avoltage"/"Acurrent" is for AC voltage/current.
                "resistance" is for two-wire measurement of resistance.
                "Fresistance" is for Four-wire measurement of resistance.
            **kwargs: Forwarded to base class.

        """
        super().__init__(parent, name, **kwargs)

        self._proper_function = proper_function
        self._header = self._headers.get(proper_function, proper_function)
        range_vals = self.function_modes[self._proper_function]["range_vals"]
        unit = self.function_modes[self._proper_function]["unit"]

        self.function = self.parent.sense_function

        self.add_parameter(
            self._proper_function,
            get_cmd=self._measure,
            get_parser=float,
            unit=unit,
            docstring="Make measurements, place them in a reading buffer, and "
            "return the last reading.",
            # a reading in a snapshot adds to the buffer
            snapshot_value=False,
        )

        self.auto_range: Parameter[bool, Self] = self.add_parameter(
            "auto_range",
            get_cmd=f":SENSe:{self._header}:RANGe:AUTO?",
            set_cmd=f":SENSe:{self._header}:RANGe:AUTO {{}}",
            val_mapping=create_on_off_val_mapping(on_val="1", off_val="0"),
            docstring="Determine if the measurement range is set manually or "
            "automatically for the selected measure function.",
        )
        """Determine if the measurement range is set manually or automatically for the selected measure function."""

        self.range: Parameter[float, Self] = self.add_parameter(
            "range",
            get_cmd=f":SENSe:{self._header}:RANGe?",
            set_cmd=f":SENSe:{self._header}:RANGe {{}}",
            vals=range_vals,
            get_parser=float,
            unit=unit,
            docstring="Determine the positive full-scale measure range.",
        )
        """Determine the positive full-scale measure range."""

        self.nplc: Parameter[float, Self] = self.add_parameter(
            "nplc",
            get_cmd=f":SENSe:{self._header}:NPLCycles?",
            set_cmd=f":SENSe:{self._header}:NPLCycles {{}}",
            vals=Numbers(0.01, 10),
            get_parser=float,
            docstring="Set the time that the input signal is measured for the "
            "selected function.(NPLC = number of power line cycles)",
        )
        """Set the time that the input signal is measured for the selected function.(NPLC = number of power line cycles)"""

        self.auto_delay: Parameter[bool, Self] = self.add_parameter(
            "auto_delay",
            get_cmd=f":SENSe:{self._header}:DELay:AUTO?",
            set_cmd=f":SENSe:{self._header}:DELay:AUTO {{}}",
            val_mapping=create_on_off_val_mapping(on_val="ON", off_val="OFF"),
            docstring="Enable or disable the automatic delay that occurs "
            "before each measurement.",
        )
        """Enable or disable the automatic delay that occurs before each measurement."""

        self.user_number: Parameter[int, Self] = self.add_parameter(
            "user_number",
            get_cmd=None,
            set_cmd=None,
            initial_value=1,
            vals=Ints(1, 5),
            docstring="Set the user number for user-defined delay, 1 to 5. "
            "Starts at 1.",
        )
        """Set the user number for user-defined delay, 1 to 5. Starts at 1."""

        self.user_delay: Parameter[float, Self] = self.add_parameter(
            "user_delay",
            get_cmd=self._get_user_delay,
            set_cmd=self._set_user_delay,
            vals=Numbers(0, 1e4),
            unit="second",
            docstring="Set a user-defined delay that you can use in the trigger model.",
        )
        """Set a user-defined delay that you can use in the trigger model."""

        self.auto_zero: Parameter[bool, Self] = self.add_parameter(
            "auto_zero",
            get_cmd=f":SENSe:{self._header}:AZERo?",
            set_cmd=f":SENSe:{self._header}:AZERo {{}}",
            val_mapping=create_on_off_val_mapping(on_val="1", off_val="0"),
            docstring="Enable or disable automatic updates to the internal "
            "reference measurements (autozero) of the instrument.",
        )
        """Enable or disable automatic updates to the internal reference measurements (autozero) of the instrument."""

        self.average: Parameter[bool, Self] = self.add_parameter(
            "average",
            get_cmd=f":SENSe:{self._header}:AVERage?",
            set_cmd=f":SENSe:{self._header}:AVERage {{}}",
            val_mapping=create_on_off_val_mapping(on_val="1", off_val="0"),
            docstring="Enable or disable the averaging filter for measurements "
            "of the selected function.",
        )
        """Enable or disable the averaging filter for measurements of the selected function."""

        self.average_count: Parameter[int, Self] = self.add_parameter(
            "average_count",
            get_cmd=f":SENSe:{self._header}:AVERage:COUNt?",
            set_cmd=f":SENSe:{self._header}:AVERage:COUNt {{}}",
            get_parser=int,
            # accept whole-number floats such as 10.0 but send them as int
            vals=PermissiveInts(1, 100),
            set_parser=round,
            docstring="Set the number of measurements that are averaged when "
            "filtering is enabled.",
        )
        """Set the number of measurements that are averaged when filtering is enabled."""

        self.average_type: Parameter[str, Self] = self.add_parameter(
            "average_type",
            get_cmd=f":SENSe:{self._header}:AVERage:TCONtrol?",
            set_cmd=f":SENSe:{self._header}:AVERage:TCONtrol {{}}",
            vals=Enum("REP", "rep", "MOV", "mov"),
            docstring="Set the type of averaging filter that is used for the "
            "selected measure function when the measurement filter "
            "is enabled.",
        )
        """Set the type of averaging filter that is used for the selected measure function when the measurement filter is enabled."""

    def _get_user_delay(self) -> float:
        get_cmd = f":SENSe:{self._header}:DELay:USER{self.user_number()}?"
        return float(self.ask(get_cmd))

    def _set_user_delay(self, value: float) -> None:
        set_cmd = f":SENSe:{self._header}:DELay:USER{self.user_number()} {value}"
        self.write(set_cmd)

    def _measure(self) -> float | str:
        buffer_name = self.parent.buffer_name()
        return float(self.ask(f":MEASure? '{buffer_name}'"))

    def clear_trace(self, buffer_name: str = "defbuffer1") -> None:
        """
        Clear the data buffer
        """
        self.write(f":TRACe:CLEar '{buffer_name}'")

    def auto_zero_once(self) -> None:
        """
        Cause the instrument to refresh the reference and zero measurements
        once.
        """
        self.write(":SENSe:AZERo:ONCE")


class Keithley7510DigitizeSense(InstrumentChannel["Keithley7510"]):
    """
    The Digitize sense module of the Keithley 7510 DMM.
    """

    function_modes: ClassVar[dict[str, _FunctionMode]] = {
        "None": {"name": '"NONE"', "unit": "", "range_vals": None},
        "voltage": {
            "name": '"VOLT"',
            "unit": "V",
            "range_vals": Numbers(0.1, 1000),
        },
        "current": {
            "name": '"CURR"',
            "unit": "V",
            "range_vals": Numbers(10e-6, 10),
        },
    }

    def __init__(self, parent: "Keithley7510", name: str, proper_function: str) -> None:
        super().__init__(parent, name)

        self._proper_function = proper_function
        range_vals = self.function_modes[self._proper_function]["range_vals"]
        unit = self.function_modes[self._proper_function]["unit"]

        self.function = self.parent.digi_sense_function

        self.add_parameter(
            self._proper_function,
            get_cmd=self._measure,
            unit=unit,
            docstring="Make measurements, place them in a reading buffer, and "
            "return the last reading.",
            # a snapshot takes no reading; while a measure function is active,
            # the instrument refuses one (error 2801) and the query times out
            snapshot_value=False,
        )

        self.range: Parameter[float, Self] = self.add_parameter(
            "range",
            get_cmd=f":SENSe:DIGitize:{self._proper_function}:RANGe?",
            set_cmd=f":SENSe:DIGitize:{self._proper_function}:RANGe {{}}",
            vals=range_vals,
            get_parser=float,
            unit=unit,
            docstring="Determine the positive full-scale measure range.",
        )
        """Determine the positive full-scale measure range."""

        self.input_impedance: Parameter[str, Self] = self.add_parameter(
            "input_impedance",
            get_cmd=":SENSe:DIGitize:VOLTage:INPutimpedance?",
            set_cmd=":SENSe:DIGitize:VOLTage:INPutimpedance {}",
            vals=Enum("AUTO", "MOHM10"),
            docstring="Determine when the 10 MΩ input divider is enabled. "
            "'MOHM10' means 10 MΩ for all ranges.",
        )
        """Determine when the 10 MΩ input divider is enabled. 'MOHM10' means 10 MΩ for all ranges."""

        self.acq_rate: Parameter[int, Self] = self.add_parameter(
            "acq_rate",
            get_cmd=f":SENSe:DIGitize:{self._proper_function}:SRATE?",
            set_cmd=f":SENSe:DIGitize:{self._proper_function}:SRATE {{}}",
            # the manual does not document the response format, so accept
            # both integer and exponent notation
            get_parser=lambda s: int(float(s)),
            vals=Ints(1000, 1000000),
            docstring="Define the precise acquisition rate at which the "
            "digitizing measurements are made.",
        )
        """Define the precise acquisition rate at which the digitizing measurements are made."""

        self.aperture: Parameter[str, Self] = self.add_parameter(
            "aperture",
            get_cmd=f":SENSe:DIGitize:{self._proper_function}:APERture?",
            set_cmd=f":SENSe:DIGitize:{self._proper_function}:APERture {{}}",
            unit="s",
            docstring="Determine the aperture setting.",
        )
        """Determine the aperture setting."""

        self.count: Parameter[int, Self] = self.add_parameter(
            "count",
            get_cmd="SENSe:DIGitize:COUNt?",
            set_cmd="SENSe:DIGitize:COUNt {}",
            get_parser=int,
            vals=Ints(1, 55000000),
            # refused while a measure function is active (error 2800)
            snapshot_get=False,
            docstring="Set the number of measurements to digitize when a "
            "measurement is requested",
        )
        """Set the number of measurements to digitize when a measurement is requested"""

    def _measure(self) -> float | str:
        buffer_name = self.parent.buffer_name()
        return float(self.ask(f":MEASure:DIGitize? '{buffer_name}'"))


class Keithley7510(VisaInstrument):
    """
    The QCoDeS driver for the Keithley 7510 DMM
    """

    default_terminator = "\n"

    def __init__(
        self,
        name: str,
        address: str,
        **kwargs: "Unpack[VisaInstrumentKWArgs]",
    ):
        """
        Create an instance of the instrument.

        Args:
            name: Name of the instrument instance
            address: Visa-resolvable instrument address
            **kwargs: kwargs are forwarded to base class.

        """
        super().__init__(name, address, **kwargs)

        self.sense_function: Parameter[str, Self] = self.add_parameter(
            "sense_function",
            set_cmd=self._set_sense_function,
            get_cmd=":SENSe:FUNCtion?",
            get_parser=_unquote,
            val_mapping={
                **{
                    key: _unquote(value["name"])
                    for key, value in Keithley7510Sense.function_modes.items()
                },
                "None": "NONE",
            },
            docstring="Add sense functions listed in the function modes. "
            "Reads 'None' while a digitize function is active.",
        )
        """Add sense functions listed in the function modes. Reads 'None' while a digitize function is active."""
        # 'None' can only be read: the instrument refuses NONE (error 2809),
        # and selecting a digitize function leaves the measure function.
        # Set here, since add_parameter takes vals from val_mapping if given
        self.sense_function.vals = Enum(*Keithley7510Sense.function_modes.keys())

        self.digi_sense_function: Parameter[str, Self] = self.add_parameter(
            "digi_sense_function",
            set_cmd=self._set_digi_sense_function,
            get_cmd=":DIGitize:FUNCtion?",
            get_parser=_unquote,
            val_mapping={
                key: _unquote(value["name"])
                for key, value in Keithley7510DigitizeSense.function_modes.items()
            },
            docstring="Make readings using the active digitize function. "
            "Reads 'None' while a measure function is active.",
        )
        """Make readings using the active digitize function. Reads 'None' while a measure function is active."""
        # 'None' can only be read: the instrument refuses NONE (error 2835),
        # and selecting a measure function leaves the digitize function.
        # Set here, since add_parameter takes vals from val_mapping if given
        self.digi_sense_function.vals = Enum(
            *(key for key in Keithley7510DigitizeSense.function_modes if key != "None")
        )

        self.buffer_name: Parameter[str, Self] = self.add_parameter(
            "buffer_name",
            get_cmd=None,
            set_cmd=None,
            docstring="Name of the reading buffer in use.",
        )
        """Name of the reading buffer in use."""

        self.trigger_block_list: Parameter[str, Self] = self.add_parameter(
            "trigger_block_list",
            get_cmd=":TRIGger:BLOCk:LIST?",
            docstring="Return the settings for all trigger model blocks.",
        )
        """Return the settings for all trigger model blocks."""

        self.trigger_in_ext_edge: Parameter[str, Self] = self.add_parameter(
            "trigger_in_ext_edge",
            get_cmd=":TRIGger:EXTernal:IN:EDGE?",
            set_cmd=":TRIGger:EXTernal:IN:EDGE {}",
            vals=Enum("FALL", "RIS", "falling", "rising", "EITH", "either"),
            docstring="Type of edge that is detected as an input on the "
            "external trigger in line",
        )
        """Type of edge that is detected as an input on the external trigger in line"""

        self.overrun_status: Parameter[str, Self] = self.add_parameter(
            "overrun_status",
            get_cmd=":TRIGger:EXTernal:IN:OVERrun?",
            docstring="Return the event detector overrun status.",
        )
        """Return the event detector overrun status."""

        self.digitize_trigger: Parameter[str, Self] = self.add_parameter(
            "digitize_trigger",
            get_cmd=":TRIGger:DIGitize:STIMulus?",
            set_cmd=":TRIGger:DIGitize:STIMulus {}",
            vals=Enum("EXT", "external", "NONE"),
            # refused while a measure function is active (error 2800)
            snapshot_get=False,
            docstring="Set the instrument to digitize a measurement the next "
            "time it detects the specified trigger event.",
        )
        """Set the instrument to digitize a measurement the next time it detects the specified trigger event."""

        self.system_errors: Parameter[str, Self] = self.add_parameter(
            "system_errors",
            get_cmd=":SYSTem:ERRor?",
            # a read removes the error from the event log
            snapshot_value=False,
            docstring="Return the oldest unread error message from the event "
            "log and removes it from the log.",
        )
        """Return the oldest unread error message from the event log and removes it from the log."""

        for proper_sense_function in Keithley7510Sense.function_modes:
            self.add_submodule(
                f"_sense_{proper_sense_function}",
                Keithley7510Sense(self, "sense", proper_sense_function),
            )

        for proper_sense_function in Keithley7510DigitizeSense.function_modes:
            # 'None' is no function, so it has no settings to query
            if proper_sense_function == "None":
                continue
            self.add_submodule(
                f"_digi_sense_{proper_sense_function}",
                Keithley7510DigitizeSense(self, "digi_sense", proper_sense_function),
            )

        self.buffer_name("defbuffer1")
        self.buffer(name=self.buffer_name())
        self.connect_message()

    def _set_sense_function(self, function: str) -> None:
        self.write(f':SENSe:FUNCtion "{function}"')
        # selecting a measure function leaves the digitize function
        self.digi_sense_function.cache.invalidate()

    def _set_digi_sense_function(self, function: str) -> None:
        self.write(f':DIGitize:FUNCtion "{function}"')
        # selecting a digitize function leaves the measure function
        self.sense_function.cache.invalidate()

    @property
    def sense(self) -> Keithley7510Sense:
        """
        We have different sense modules depending on the sense function.

        Return the correct source module based on the sense function.
        """
        sense_function = self.sense_function.get_latest()
        if sense_function in (None, "None"):
            # reset() and the front panel can end digitizing unnoticed
            sense_function = self.sense_function()
        if sense_function == "None":
            raise AttributeError(
                "A digitize function is active: use 'sense_function()' to "
                "select a measure function first"
            )
        submodule = self.submodules[f"_sense_{sense_function}"]
        return cast("Keithley7510Sense", submodule)

    @property
    def digi_sense(self) -> Keithley7510DigitizeSense:
        """
        We have different sense modules depending on the sense function.

        Return the correct source module based on the sense function.
        """
        if self.digi_sense_function() == "None":
            raise AttributeError(
                "Please use 'digi_sense_function()' to select a digitize function first"
            )
        sense_function = (
            self.digi_sense_function.get_latest() or self.digi_sense_function()
        )
        submodule = self.submodules[f"_digi_sense_{sense_function}"]
        return cast("Keithley7510DigitizeSense", submodule)

    def buffer(
        self, name: str, size: int | None = None, style: str = ""
    ) -> Keithley7510Buffer:
        self.buffer_name(name)
        if f"_buffer_{name}" in self.submodules:
            return cast("Keithley7510Buffer", self.submodules[f"_buffer_{name}"])
        new_buffer = Keithley7510Buffer(parent=self, name=name, size=size, style=style)
        self.add_submodule(f"_buffer_{name}", new_buffer)
        return new_buffer

    def initiate(self) -> None:
        """
        This command starts the trigger model.
        """
        self.write(":INITiate")

    def wait(self) -> None:
        """
        This command postpones the execution of subsequent commands until all
        previous overlapped commands are finished.
        """
        self.write("*WAI")

    def trigger_in_ext_clear(self) -> None:
        """
        Clear the trigger event on the external in line. This also discards
        the event history and clears the overrun status.
        """
        self.write(":TRIGger:EXTernal:IN:CLEar")

    def clear_status(self) -> None:
        """
        This command clears the event registers of the Questionable Event and
        Operation Event Register set. It does not affect the Questionable Event
        Enable or Operation Event Enable registers.
        """
        self.write("*CLS")

    def reset(self) -> None:
        """
        Returns the instrument to default settings, cancels all pending
        commands.
        """
        self.write("*RST")
