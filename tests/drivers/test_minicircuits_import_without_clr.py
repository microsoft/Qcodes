"""Tests that the Mini-Circuits drivers can be imported without pythonnet.

Only the USB SPDT driver needs ``clr`` from ``pythonnet`` and a .NET runtime,
so a missing ``clr``, as on Linux, must not prevent importing the others.
"""

import importlib
import sys

import pytest

import qcodes.instrument_drivers
from qcodes.instrument import Instrument

_PACKAGE = "qcodes.instrument_drivers.Minicircuits"
_USB_SPDT_MODULE = f"{_PACKAGE}._minicircuits_usb_spdt"
_RC_SPDT_MODULE = f"{_PACKAGE}._minicircuits_rc_spdt"


@pytest.fixture(autouse=True)
def _without_clr(monkeypatch: pytest.MonkeyPatch) -> None:
    # A None entry in sys.modules makes `import clr` raise ImportError,
    # whether or not pythonnet is installed.
    monkeypatch.setitem(sys.modules, "clr", None)
    # Python imports a module only once, so every module of the package is
    # removed to make it run again, including any driver added later that
    # imports clr; monkeypatch puts back the originals afterwards.
    for name in list(sys.modules):
        if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
            monkeypatch.delitem(sys.modules, name)
    # Importing the package also sets it as an attribute of its parent package.
    # Removing that attribute here makes monkeypatch put back the original
    # afterwards too, so it matches sys.modules again after the test.
    monkeypatch.delattr(qcodes.instrument_drivers, "Minicircuits", raising=False)


def test_rc_spdt_imports_without_clr() -> None:
    rc_spdt = importlib.import_module(_RC_SPDT_MODULE)
    assert hasattr(rc_spdt, "MiniCircuitsRCSPDT")


def test_usb_spdt_requires_clr_when_created() -> None:
    usb_spdt = importlib.import_module(_USB_SPDT_MODULE)
    with pytest.raises(ImportError, match="Module clr not found"):
        usb_spdt.MiniCircuitsUsbSPDT("usb_spdt")
    assert not Instrument.exist("usb_spdt")
