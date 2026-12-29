import pytest

from qcodes.parameters import (
    DelegateGroup,
    DelegateGroupParameter,
    GroupedParameter,
    Parameter,
)


class Gates:
    """Two voltage sources that record what is written to them."""

    def __init__(self) -> None:
        self.voltages = {"a": 0.1, "b": 0.2}
        self.writes: list[tuple[str, float]] = []
        self.sources = {name: self._make_source(name) for name in self.voltages}

    def _make_source(self, name: str) -> Parameter:
        def write(value: float) -> None:
            self.writes.append((name, value))
            self.voltages[name] = value

        return Parameter(
            name, unit="V", get_cmd=lambda: self.voltages[name], set_cmd=write
        )


@pytest.fixture(name="gates")
def _make_gates() -> Gates:
    return Gates()


@pytest.fixture(name="grouped")
def _make_grouped(gates: Gates) -> GroupedParameter:
    """Both gates as one parameter, with gate a in mV."""
    group = DelegateGroup(
        "gates",
        parameters=[
            DelegateGroupParameter("a", gates.sources["a"], scale=1e-3, unit="mV"),
            DelegateGroupParameter("b", gates.sources["b"]),
        ],
    )
    return GroupedParameter("gates", group=group)


def test_set_applies_the_scale_once(gates: Gates, grouped: GroupedParameter) -> None:
    grouped({"a": 250, "b": 0.5})

    assert gates.writes == [("a", 0.25), ("b", 0.5)]
    assert grouped() == (250, 0.5)


def test_set_leaves_the_other_parameters_alone(
    gates: Gates, grouped: GroupedParameter
) -> None:
    grouped({"b": 0.5})

    assert gates.writes == [("b", 0.5)]
    assert gates.voltages == {"a": 0.1, "b": 0.5}


def test_set_follows_the_order_of_the_group(
    gates: Gates, grouped: GroupedParameter
) -> None:
    grouped({"b": 0.5, "a": 250})

    assert gates.writes == [("a", 0.25), ("b", 0.5)]


def test_set_raises_before_setting_anything(
    gates: Gates, grouped: GroupedParameter
) -> None:
    with pytest.raises(KeyError, match="'c'"):
        grouped({"a": 250, "c": 1})
    with pytest.raises(RuntimeError, match="at least one group parameter"):
        grouped({})

    assert gates.writes == []
