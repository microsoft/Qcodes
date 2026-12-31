"""
Test properties of the coordinate transforms in the field vector module to
test if everything has been correctly implemented.
"""

import json
from functools import partial

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis.strategies import floats, tuples

from qcodes.math_utils import (
    CartesianVector,
    CylindricalVector,
    SphericalVector,
)
from qcodes.math_utils.field_vector import FieldVector
from qcodes.utils import NumpyJSONEncoder

round10 = partial(round, ndigits=10)


# to avoid floating point errors we round to 10 digits
random_coordinates = {
    "cartesian": tuples(
        floats(min_value=0, max_value=1).map(round10),  # x
        floats(min_value=0, max_value=1).map(round10),  # y
        floats(min_value=0, max_value=1).map(round10),  # z
    ),
    "spherical": tuples(
        floats(min_value=0, max_value=1).map(round10),  # r
        floats(min_value=0, max_value=180).map(round10),  # theta
        floats(min_value=0, max_value=180).map(round10),  # phi
    ),
    "cylindrical": tuples(
        floats(min_value=0, max_value=1).map(round10),  # rho
        floats(min_value=0, max_value=180).map(round10),  # phi
        floats(min_value=0, max_value=1).map(round10),  # z
    ),
}


@given(random_coordinates["spherical"])
@settings(max_examples=10)
def test_spherical_properties(spherical_coords: tuple[float, float, float]) -> None:
    """
    If the cartesian to spherical transform has been correctly implemented
    then we expect certain symmetrical properties
    """
    # Generate a random coordinate in spherical representation
    spherical0 = dict(zip(["r", "theta", "phi"], spherical_coords))
    cartisian0 = FieldVector(**spherical0).get_components("x", "y", "z")

    # Mirror the theta angle in the xy-plane.
    # This should flip the sign of the z-coordinate
    spherical1 = dict(spherical0)
    spherical1["theta"] = 180 - spherical0["theta"]
    cartisian1 = FieldVector(**spherical1).get_components("x", "y", "z")
    assert np.allclose(cartisian0, cartisian1 * np.array([1, 1, -1]))

    # Add 180 to the phi coordinate.
    # This should flip the sign of the xy coordinate
    spherical2 = dict(spherical0)
    spherical2["phi"] = 180 + spherical0["phi"]
    cartisian2 = FieldVector(**spherical2).get_components("x", "y", "z")
    assert np.allclose(cartisian0, cartisian2 * np.array([-1, -1, 1]))

    # Mirroring the theta angle in the xy-plane
    # and adding 180 to the phi coordinate
    # should flip all cartesian coordinates
    spherical3 = dict(spherical0)
    spherical3["theta"] = 180 - spherical0["theta"]  # should only flip z
    spherical3["phi"] = 180 + spherical0["phi"]  # should flip xy
    cartisian3 = FieldVector(**spherical3).get_components("x", "y", "z")
    assert np.allclose(cartisian0, cartisian3 * np.array([-1, -1, -1]))

    # Finally, flipping the sign of the r coordinate
    # should flip all cartesian coordinates
    spherical4 = dict(spherical0)
    spherical4["r"] = -spherical0["r"]  # This should flip all coordinates
    cartisian4 = FieldVector(**spherical4).get_components("x", "y", "z")
    assert np.allclose(cartisian0, cartisian4 * np.array([-1, -1, -1]))


@given(random_coordinates["cylindrical"])
@settings(max_examples=10)
def test_cylindrical_properties(
    cylindrical_coords: tuple[float, float, float],
) -> None:
    """
    If the cartesian to cylindrical transform has been correctly implemented
    then we expect certain symmetrical properties
    """
    # Generate a random coordinate in cylindrical representation
    cylindrical0 = dict(zip(["rho", "phi", "z"], cylindrical_coords))
    cartisian0 = FieldVector(**cylindrical0).get_components("x", "y", "z")

    # If we flip the sign of the rho coordinate, we will flip the xy coordinate
    cylindrical1 = dict(cylindrical0)
    cylindrical1["rho"] *= -1
    cartisian1 = FieldVector(**cylindrical1).get_components("x", "y", "z")

    assert np.allclose(cartisian0, cartisian1 * np.array([-1, -1, 1]))


@given(random_coordinates["cylindrical"], random_coordinates["spherical"])
@settings(max_examples=10)
def test_triangle_inequality(
    cylindrical_coords: tuple[float, float, float],
    spherical_coords: tuple[float, float, float],
) -> None:
    cylindrical0 = FieldVector(**dict(zip(["rho", "phi", "z"], cylindrical_coords)))
    spherical0 = FieldVector(**dict(zip(["r", "phi", "theta"], spherical_coords)))

    assert (cylindrical0 + spherical0).norm() <= (
        cylindrical0.norm() + spherical0.norm()
    )
    assert cylindrical0.distance(spherical0) <= (
        cylindrical0.norm() + spherical0.norm()
    )


@given(random_coordinates["cartesian"])
@settings(max_examples=10)
def test_homogeneous_roundtrip(cartesian0: tuple[float, float, float]) -> None:
    vec = FieldVector(**dict(zip("xyz", cartesian0)))
    h_vec = 13 * vec.as_homogeneous()

    assert np.allclose(
        vec.get_components(*"xyz"),
        FieldVector.from_homogeneous(h_vec).get_components(*"xyz"),
    )


@given(random_coordinates["spherical"])
@settings(max_examples=10)
def test_json_dump(spherical0: tuple[float, float, float]) -> None:
    vec = FieldVector(**dict(zip(["r", "phi", "theta"], spherical0)))
    dump = json.dumps(vec, cls=NumpyJSONEncoder)

    assert json.loads(dump) == {
        "__class__": FieldVector.__name__,
        "__args__": [vec.x, vec.y, vec.z],
    }


def test_all_attributes_are_floats() -> None:
    cartesian0 = (400, 200, 300)
    cylindrical0 = (1, 52, 0)
    spherical0 = (1, 78, 145)

    cartesian = FieldVector(**dict(zip("xyz", cartesian0)))
    cylindrical = FieldVector(**dict(zip(["rho", "phi", "z"], cylindrical0)))
    spherical = FieldVector(**dict(zip(["r", "phi", "theta"], spherical0)))

    # Test that all attributes are floats upon creation
    for fv in [cartesian, cylindrical, spherical]:
        for attr in FieldVector.attributes:
            assert isinstance(getattr(fv, attr), float)

    # Test that all attributes are floats even after setting components
    for fv in [cartesian, cylindrical, spherical]:
        for set_comp in FieldVector.attributes:
            fv.set_component(**{set_comp: 1})

            for attr in FieldVector.attributes:
                assert isinstance(getattr(fv, attr), float)


def test_coordinate_named_tuples() -> None:
    vector = FieldVector(x=0.1, y=0.2, z=0.3)

    cartesian = CartesianVector(*vector.get_components("x", "y", "z"))
    spherical = SphericalVector(*vector.get_components("r", "theta", "phi"))
    cylindrical = CylindricalVector(*vector.get_components("rho", "phi", "z"))

    assert cartesian.x == 0.1
    assert spherical.field == vector.r
    assert cylindrical.rho == vector.rho
    # they are tuples, so they compare equal to and unpack like plain tuples
    assert cartesian == (0.1, 0.2, 0.3)
    x, y, z = cartesian
    assert (x, y, z) == (0.1, 0.2, 0.3)
    # and they are stored as plain lists in JSON, like other tuples
    assert json.loads(json.dumps(cartesian, cls=NumpyJSONEncoder)) == [0.1, 0.2, 0.3]


def test_incomplete_vector_has_no_derived_values() -> None:
    fv = FieldVector(x=1)
    assert fv.y is None
    assert fv.r is None
    assert fv.theta is None
    assert fv.phi is None


def test_set_vector() -> None:
    fv = FieldVector(x=1, y=0, z=0)
    fv.set_vector(r=2, theta=0, phi=0)
    assert fv.is_equal(FieldVector(x=0, y=0, z=2))


def test_is_equal() -> None:
    a = FieldVector(x=1, y=2, z=3)
    assert a.is_equal(FieldVector(x=1, y=2, z=3))
    assert not a.is_equal(FieldVector(x=1, y=2, z=4))


def test_setitem() -> None:
    fv = FieldVector(x=1, y=2, z=3)
    fv["x"] = 5
    assert fv.x == 5


def test_scalar_arithmetic() -> None:
    a = FieldVector(x=1, y=2, z=3)
    assert (a * 2).is_equal(FieldVector(x=2, y=4, z=6))
    assert (2 * a).is_equal(FieldVector(x=2, y=4, z=6))
    assert (a / 2).is_equal(FieldVector(x=0.5, y=1, z=1.5))
    assert (-a).is_equal(FieldVector(x=-1, y=-2, z=-3))


def test_unsupported_operand_returns_not_implemented() -> None:
    fv = FieldVector(x=1, y=2, z=3)
    for op in (fv.__mul__, fv.__rmul__, fv.__truediv__, fv.__add__, fv.__sub__):
        assert op("x") is NotImplemented


def test_repr_formats() -> None:
    fv = FieldVector(x=1, y=0, z=0)
    expected = {
        "cartesian": "FieldVector(x=",
        "spherical": "FieldVector(r=",
        "cylindrical": "FieldVector(rho=",
        "other": "<qcodes.math_utils.field_vector.FieldVector",
    }
    for fmt, prefix in expected.items():
        fv.repr_format = fmt
        assert repr(fv).startswith(prefix)


@pytest.mark.parametrize("dtype", [int, float])
def test_from_homogeneous_does_not_change_the_input(dtype: type) -> None:
    h_vec = np.array([2, 4, 6, 2], dtype=dtype)

    vec = FieldVector.from_homogeneous(h_vec)

    assert vec.get_components(*"xyz") == [1, 2, 3]
    np.testing.assert_array_equal(h_vec, [2, 4, 6, 2])
