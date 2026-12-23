import logging
import re
import sqlite3
from functools import partial
from threading import current_thread, main_thread
from typing import TYPE_CHECKING

import numpy as np
import pytest

from qcodes.dataset import new_data_set
from qcodes.dataset.data_set import DataSet
from qcodes.dataset.descriptions.dependencies import InterDependencies_
from qcodes.dataset.measurements import DataSaver, Measurement
from qcodes.dataset.sqlite.connection import AtomicConnection, atomic, transaction
from qcodes.parameters import ManualParameter, ParamSpecBase
from qcodes.validators import Strings

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_mock import MockerFixture

    from qcodes.dataset.data_set_protocol import DataSetProtocol

CALLBACK_COUNT = 0
CALLBACK_RUN_ID = None
CALLBACK_SNAPSHOT = None


def callback(
    result_list: "list[tuple[object, ...]]",
    data_set_len: "int",
    state: "object",
    run_id: "int",
    snapshot: "str | None",
) -> "None":
    """
    default_callback example function implemented in the Web UI.
    """
    global CALLBACK_COUNT, CALLBACK_RUN_ID, CALLBACK_SNAPSHOT
    CALLBACK_COUNT += 1
    CALLBACK_RUN_ID = run_id
    CALLBACK_SNAPSHOT = snapshot


def reset_callback_globals() -> "None":
    global CALLBACK_COUNT, CALLBACK_RUN_ID, CALLBACK_SNAPSHOT
    CALLBACK_COUNT = 0
    CALLBACK_RUN_ID = None
    CALLBACK_SNAPSHOT = None


@pytest.mark.usefixtures("experiment")
def test_default_callback() -> None:
    """
    The Web UI needs to know the results of an experiment with the metadata.
    So a default_callback class variable is set by the Web UI with a callback
    to introspect the data.
    """
    test_set = None
    reset_callback_globals()

    try:
        DataSaver.default_callback = {
            "run_tables_subscription_callback": callback,
            "run_tables_subscription_min_wait": 1,
            "run_tables_subscription_min_count": 2,
        }

        test_set = new_data_set("test-dataset")
        test_set.add_metadata("snapshot", "reasonable_snapshot")
        DataSaver(
            dataset=test_set,
            write_period=0,
            interdeps=InterDependencies_(),
            registered_parameters=[],
        )
        test_set.mark_started()
        test_set.mark_completed()
        assert CALLBACK_SNAPSHOT == "reasonable_snapshot"
        assert CALLBACK_RUN_ID is not None
        assert CALLBACK_RUN_ID > 0
        assert CALLBACK_COUNT > 0
    finally:
        DataSaver.default_callback = None
        if test_set is not None:
            test_set.conn.close()


@pytest.mark.usefixtures("experiment")
def test_default_callback_with_background_writing_not_supported() -> None:
    """
    Subscribers, such as the default callback, are not supported for a
    dataset that is written in the background, so starting it raises.
    """
    test_set = None
    try:
        DataSaver.default_callback = {
            "run_tables_subscription_callback": callback,
            "run_tables_subscription_min_wait": 1,
            "run_tables_subscription_min_count": 2,
        }

        test_set = new_data_set("test-dataset")
        test_set.add_metadata("snapshot", "reasonable_snapshot")
        DataSaver(
            dataset=test_set,
            write_period=0,
            interdeps=InterDependencies_(),
            registered_parameters=[],
        )
        with pytest.raises(
            NotImplementedError,
            match=r"written in the background.*removed with unsubscribe_all\(\)",
        ):
            test_set.mark_started(start_bg_writer=True)
        assert test_set.pristine
    finally:
        DataSaver.default_callback = None
        if test_set is not None:
            # The dataset is never completed, so stop the subscriber explicitly.
            test_set.unsubscribe_all()
            test_set.conn.close()


@pytest.mark.usefixtures("experiment")
@pytest.mark.parametrize("bg_writing", [True, False])
def test_numpy_types(bg_writing: "bool") -> None:
    """
    Test that we can save numpy types in the data set
    """

    p = ParamSpecBase(name="p", paramtype="numeric")
    p_param = ManualParameter("p")
    test_set = new_data_set("test-dataset")
    test_set.prepare(
        snapshot={},
        interdeps=InterDependencies_(standalones=(p,)),
        write_in_background=bg_writing,
    )

    idps = InterDependencies_(standalones=(p,))

    data_saver = DataSaver(
        dataset=test_set,
        write_period=0,
        interdeps=idps,
        registered_parameters=[p_param],
    )

    dtypes: list[Callable] = [
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.float16,
        np.float32,
        np.float64,
    ]

    for dtype in dtypes:
        data_saver.add_result(("p", dtype(2)))

    data_saver.flush_data_to_database()
    test_set.mark_completed()
    data = test_set.get_parameter_data("p")["p"]["p"]
    expected_data = np.ones(len(dtypes))
    expected_data[:] = 2
    np.testing.assert_array_equal(data, expected_data)


@pytest.mark.usefixtures("experiment")
@pytest.mark.parametrize(
    "numeric_type",
    [
        int,
        float,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.float16,
        np.float32,
        np.float64,
    ],
)
@pytest.mark.parametrize("bg_writing", [True, False])
def test_saving_numeric_values_as_text(
    numeric_type: "Callable[[int], int | float | np.integer | np.floating]",
    bg_writing: "bool",
) -> None:
    """
    Test the saving numeric values into 'text' parameter raises an exception
    """
    p = ParamSpecBase("p", "text")
    p_param = ManualParameter("p", vals=Strings())
    test_set = new_data_set("test-dataset")
    test_set.set_interdependencies(InterDependencies_(standalones=(p,)))
    test_set.mark_started(start_bg_writer=bg_writing)

    idps = InterDependencies_(standalones=(p,))

    data_saver = DataSaver(
        dataset=test_set,
        write_period=0,
        interdeps=idps,
        registered_parameters=[p_param],
    )

    try:
        value = numeric_type(2)

        gottype = np.array(value).dtype

        msg = re.escape(
            f"Parameter {p.name} is of type "
            f'"{p.type}", but got a result of '
            f"type {gottype} ({value})."
        )
        with pytest.raises(ValueError, match=msg):
            data_saver.add_result((p.name, value))
    finally:
        data_saver.dataset.mark_completed()
        data_saver.dataset.conn.close()  # type: ignore[attr-defined]


@pytest.mark.usefixtures("experiment")
def test_duplicated_parameter_raises() -> None:
    """
    Test that passing same parameter multiple times to ``add_result`` raises an exception
    """
    p = ParamSpecBase("p", "text")
    p_param = ManualParameter("p", vals=Strings())

    test_set = new_data_set("test-dataset")
    test_set.set_interdependencies(InterDependencies_(standalones=(p,)))
    test_set.mark_started()

    idps = InterDependencies_(standalones=(p,))

    data_saver = DataSaver(
        dataset=test_set,
        write_period=0,
        interdeps=idps,
        registered_parameters=[p_param],
    )

    try:
        msg = re.escape(
            "Not all parameter names are unique. Got multiple values for ['p']"
        )
        with pytest.raises(ValueError, match=msg):
            data_saver.add_result((p.name, 1), (p.name, 1))
    finally:
        data_saver.dataset.mark_completed()
        data_saver.dataset.conn.close()  # type: ignore[attr-defined]


def _fail_insert_of(dataset: "DataSetProtocol", value: int) -> None:
    assert isinstance(dataset, DataSet)
    with atomic(dataset.conn) as conn:
        transaction(
            conn,
            f'CREATE TRIGGER "fail_{dataset.run_id}" BEFORE INSERT ON '
            f'"{dataset.table_name}" WHEN NEW.x = {value} '
            "BEGIN SELECT RAISE(ABORT, 'write failed'); END",
        )


def _saved_x(dataset: "DataSetProtocol") -> list[float]:
    return list(dataset.get_parameter_data()["x"]["x"])


def _background_measurement() -> tuple[Measurement, ManualParameter]:
    x = ManualParameter("x")
    meas = Measurement()
    meas.register_parameter(x)
    return meas, x


def _write_now(datasaver: DataSaver) -> None:
    datasaver.dataset._flush_data_to_database(block=True)


def _assert_foreground_measurement_works() -> None:
    meas, x = _background_measurement()
    with meas.run(write_in_background=False) as datasaver:
        datasaver.add_result((x, 7))
    assert _saved_x(datasaver.dataset) == [7]


@pytest.mark.usefixtures("experiment")
def test_background_write_error_is_raised_on_exit() -> None:
    meas, x = _background_measurement()

    runner = meas.run(write_in_background=True)
    datasaver = runner.__enter__()
    datasaver.write_period = 1e9
    _fail_insert_of(datasaver.dataset, 1)
    datasaver.add_result((x, 1))

    with pytest.raises(RuntimeError, match="in the background failed") as excinfo:
        runner.__exit__(None, None, None)

    cause = excinfo.value.__cause__
    assert cause is not None
    assert "write failed" in str(cause.__cause__)
    assert datasaver.dataset.completed
    _assert_foreground_measurement_works()


@pytest.mark.usefixtures("experiment")
@pytest.mark.parametrize("next_call", ["add_result", "flush"])
def test_background_write_error_is_raised_once_at_next_call(next_call: str) -> None:
    meas, x = _background_measurement()

    with meas.run(write_in_background=True) as datasaver:
        datasaver.write_period = 1e9
        _fail_insert_of(datasaver.dataset, 1)
        datasaver.add_result((x, 1))
        _write_now(datasaver)

        call = (
            partial(datasaver.add_result, (x, 2))
            if next_call == "add_result"
            else datasaver.flush_data_to_database
        )
        with pytest.raises(RuntimeError, match="in the background failed"):
            call()

        datasaver.add_result((x, 3))
        datasaver.flush_data_to_database(block=True)

    assert datasaver.dataset.completed
    assert _saved_x(datasaver.dataset) == [3]


@pytest.mark.usefixtures("experiment")
def test_background_write_error_is_raised_by_mark_completed() -> None:
    p = ParamSpecBase(name="x", paramtype="numeric")
    dataset = new_data_set("test-dataset")
    dataset.set_interdependencies(InterDependencies_(standalones=(p,)))
    dataset.mark_started(start_bg_writer=True)
    _fail_insert_of(dataset, 1)
    dataset.add_results([{"x": 1}])

    with pytest.raises(RuntimeError, match="in the background failed"):
        dataset.mark_completed()

    assert dataset.completed
    _assert_foreground_measurement_works()
    dataset.conn.close()


@pytest.mark.usefixtures("experiment")
def test_background_write_error_only_reaches_the_failing_dataset() -> None:
    meas_1, x_1 = _background_measurement()
    meas_2, x_2 = _background_measurement()

    with meas_1.run(write_in_background=True) as datasaver_1:
        datasaver_1.write_period = 1e9
        runner_2 = meas_2.run(write_in_background=True)
        datasaver_2 = runner_2.__enter__()
        datasaver_2.write_period = 1e9
        _fail_insert_of(datasaver_2.dataset, 1)
        datasaver_2.add_result((x_2, 1))
        _write_now(datasaver_2)
        datasaver_1.add_result((x_1, 2))
        datasaver_1.flush_data_to_database(block=True)

        with pytest.raises(RuntimeError, match="in the background failed"):
            runner_2.__exit__(None, None, None)

        datasaver_1.add_result((x_1, 3))

    assert datasaver_2.dataset.completed
    assert _saved_x(datasaver_1.dataset) == [2, 3]


@pytest.mark.usefixtures("experiment")
def test_background_writer_recovers_from_failed_commit(
    mocker: "MockerFixture",
) -> None:
    meas, x = _background_measurement()
    commit = AtomicConnection.commit
    failures = [sqlite3.OperationalError("database is locked")]

    def failing_commit(conn: AtomicConnection) -> None:
        if failures and conn.total_changes and current_thread() is not main_thread():
            raise failures.pop()
        commit(conn)

    mocker.patch.object(AtomicConnection, "commit", failing_commit)

    with meas.run(write_in_background=True) as datasaver:
        datasaver.write_period = 1e9
        datasaver.add_result((x, 1))
        _write_now(datasaver)

        with pytest.raises(RuntimeError, match="in the background failed"):
            datasaver.flush_data_to_database()

        datasaver.add_result((x, 2))

    assert _saved_x(datasaver.dataset) == [2]


@pytest.mark.usefixtures("experiment")
def test_background_writer_recovers_from_failed_connect(
    mocker: "MockerFixture",
) -> None:
    meas, x = _background_measurement()

    with meas.run(write_in_background=True) as datasaver:
        datasaver.write_period = 1e9
        connect_mock = mocker.patch(
            "qcodes.dataset.data_set.connect",
            side_effect=sqlite3.OperationalError("database is locked"),
        )
        datasaver.add_result((x, 1))
        _write_now(datasaver)
        mocker.stop(connect_mock)

        with pytest.raises(RuntimeError, match="in the background failed"):
            datasaver.flush_data_to_database()

        datasaver.add_result((x, 2))

    assert _saved_x(datasaver.dataset) == [2]


@pytest.mark.usefixtures("experiment")
@pytest.mark.parametrize("body_error", [ValueError, KeyboardInterrupt])
def test_background_write_error_does_not_replace_body_exception(
    body_error: type[BaseException], caplog: pytest.LogCaptureFixture
) -> None:
    meas, x = _background_measurement()
    error = body_error("body failed")

    runner = meas.run(write_in_background=True)

    def measure() -> None:
        with runner as datasaver:
            datasaver.write_period = 1e9
            _fail_insert_of(datasaver.dataset, 1)
            datasaver.add_result((x, 1))
            raise error

    with (
        caplog.at_level(logging.ERROR, logger="qcodes.dataset.measurements"),
        pytest.raises(body_error) as excinfo,
    ):
        measure()

    assert excinfo.value is error
    assert runner.ds.completed
    [record] = [
        r
        for r in caplog.records
        if r.name == "qcodes.dataset.measurements" and r.levelno == logging.ERROR
    ]
    assert record.exc_info
    assert "in the background failed" in str(record.exc_info[1])
    _assert_foreground_measurement_works()


@pytest.mark.usefixtures("experiment")
@pytest.mark.parametrize("close_fails", [False, True])
def test_background_writer_recovers_from_failed_rollback(
    close_fails: bool, mocker: "MockerFixture"
) -> None:
    meas, x = _background_measurement()
    rollback = AtomicConnection.rollback
    close = AtomicConnection.close

    def failing_rollback(conn: AtomicConnection) -> None:
        if current_thread() is not main_thread():
            raise sqlite3.OperationalError("rollback failed")
        rollback(conn)

    def failing_close(conn: AtomicConnection) -> None:
        close(conn)
        if close_fails and current_thread() is not main_thread():
            raise sqlite3.OperationalError("close failed")

    mocker.patch.object(AtomicConnection, "rollback", failing_rollback)
    mocker.patch.object(AtomicConnection, "close", failing_close)

    with meas.run(write_in_background=True) as datasaver:
        datasaver.write_period = 1e9
        _fail_insert_of(datasaver.dataset, 1)
        datasaver.add_result((x, 1))
        _write_now(datasaver)

        with pytest.raises(RuntimeError, match="in the background failed"):
            datasaver.flush_data_to_database()

        datasaver.add_result((x, 2))

    assert datasaver.dataset.completed
    assert _saved_x(datasaver.dataset) == [2]
