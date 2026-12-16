from datetime import UTC, datetime
from unittest.mock import MagicMock

import pyodbc
import pytest

from src.repository import DispatchRepository, SqlServerRepository, StayRecord


@pytest.fixture
def mock_odbc(mocker):
    conn = MagicMock()
    conn.closed = False
    cursor = MagicMock()
    conn.cursor.return_value = cursor
    connect = mocker.patch("src.repository.pyodbc.connect", return_value=conn)
    return connect, conn, cursor


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "1invalid",
        "bad-name",
        "bad name",
        "despachos; DROP TABLE users;--",
        "dbo.despachos_camiones",
        "despachos_camiones\n",
        "[despachos_camiones]",
    ],
)
def test_invalid_table_names_rejected(mock_odbc, bad_name):
    connect, _, _ = mock_odbc
    with pytest.raises(ValueError):
        SqlServerRepository("Driver=ODBC;", dispatch_table=bad_name)
    with pytest.raises(ValueError):
        SqlServerRepository("Driver=ODBC;", known_plates_table=bad_name)
    connect.assert_not_called()


def test_implements_dispatch_repository_protocol(mock_odbc):
    repo = SqlServerRepository("Driver=ODBC;")
    assert isinstance(repo, DispatchRepository)


def test_connects_with_autocommit_false_and_reconnects_when_closed(mocker):
    def make_conn():
        conn = MagicMock()
        conn.closed = False
        cursor = MagicMock()
        cursor.fetchone.return_value = None
        conn.cursor.return_value = cursor
        return conn

    conn1, conn2, conn3 = make_conn(), make_conn(), make_conn()
    connect = mocker.patch("src.repository.pyodbc.connect", side_effect=[conn1, conn2, conn3])

    repo = SqlServerRepository("Driver=ODBC;Server=localhost;")
    assert repo.get_open_stay() is None
    connect.assert_called_once_with("Driver=ODBC;Server=localhost;", autocommit=False)

    # Calling again while open reuses existing connection
    assert repo.get_open_stay() is None
    assert connect.call_count == 1

    # Marking connection closed triggers reconnect on next call
    conn1.closed = True
    assert repo.get_open_stay() is None
    assert connect.call_count == 2

    # Explicit close() closes active connection and next call reconnects
    repo.close()
    conn2.close.assert_called_once()
    assert repo.get_open_stay() is None
    assert connect.call_count == 3


def test_get_open_stay_returns_record_or_none(mock_odbc):
    _, conn, cursor = mock_odbc
    arrival = datetime(2026, 5, 1, 10, 0, 0, tzinfo=UTC)
    cursor.fetchone.return_value = (7, "AA123BB", arrival, None, 0)

    repo = SqlServerRepository("Driver=ODBC;")
    stay = repo.get_open_stay()

    assert stay == StayRecord(
        id=7,
        patente="AA123BB",
        hora_llegada=arrival,
        hora_salida=None,
        confirmacion=False,
    )
    sql = cursor.execute.call_args[0][0]
    assert "despachos_camiones" in sql
    assert "hora_salida IS NULL" in sql
    assert "confirmacion = 0" in sql
    conn.commit.assert_called_once()
    cursor.close.assert_called_once()

    cursor.fetchone.return_value = None
    assert repo.get_open_stay() is None


def test_get_reversible_exit_query_and_result(mock_odbc):
    _, conn, cursor = mock_odbc
    arrival = datetime(2026, 5, 1, 8, 0, 0)
    exit_time = datetime(2026, 5, 1, 9, 0, 0)
    now = datetime(2026, 5, 1, 9, 5, 0)
    cursor.fetchone.return_value = (12, "ABC456", arrival, exit_time, 0)

    repo = SqlServerRepository("Driver=ODBC;")
    stay = repo.get_reversible_exit("ABC456", now, 900)

    assert stay == StayRecord(
        id=12,
        patente="ABC456",
        hora_llegada=arrival,
        hora_salida=exit_time,
        confirmacion=False,
    )
    sql, params = cursor.execute.call_args[0]
    assert "patente = ?" in sql
    assert "confirmacion = 0" in sql
    assert "hora_salida IS NOT NULL" in sql
    assert "DATEDIFF(SECOND," in sql
    assert "< ?" in sql
    assert "NOT EXISTS" in sql
    assert "hora_llegada >" in sql
    assert "ID >" in sql
    assert params == ("ABC456", now, 900)
    conn.commit.assert_called_once()

    cursor.fetchone.return_value = None
    assert repo.get_reversible_exit("ABC456", now, 900) is None


def test_insert_arrival_returns_scope_identity(mock_odbc):
    _, conn, cursor = mock_odbc
    now = datetime(2026, 5, 1, 10, 30, 0)
    cursor.fetchone.return_value = (42,)

    repo = SqlServerRepository("Driver=ODBC;")
    stay_id = repo.insert_arrival("AA123BB", now)

    assert stay_id == 42
    assert isinstance(stay_id, int)
    sql, params = cursor.execute.call_args[0]
    assert "INSERT INTO" in sql
    assert "despachos_camiones" in sql
    assert "SCOPE_IDENTITY()" in sql
    assert params == ("AA123BB", now)
    conn.commit.assert_called_once()


def test_insert_arrival_raises_if_no_identity(mock_odbc):
    _, conn, cursor = mock_odbc
    cursor.fetchone.return_value = (None,)
    repo = SqlServerRepository("Driver=ODBC;")

    with pytest.raises(RuntimeError):
        repo.insert_arrival("AA123BB", datetime(2026, 5, 1, 10, 30, 0))
    conn.rollback.assert_called_once()
    conn.commit.assert_not_called()


def test_mark_exit_unconfirmed_and_confirmed(mock_odbc):
    _, conn, cursor = mock_odbc
    now = datetime(2026, 5, 1, 11, 0, 0)
    repo = SqlServerRepository("Driver=ODBC;")

    repo.mark_exit(15, now)
    sql, params = cursor.execute.call_args[0]
    assert "UPDATE" in sql
    assert "hora_salida = ?" in sql
    assert "confirmacion = ?" in sql
    assert "WHERE ID = ?" in sql
    assert params == (now, 0, 15)

    repo.mark_exit(16, now, confirmed=True)
    _, params_confirmed = cursor.execute.call_args[0]
    assert params_confirmed == (now, 1, 16)
    assert conn.commit.call_count == 2


def test_clear_exit(mock_odbc):
    _, conn, cursor = mock_odbc
    repo = SqlServerRepository("Driver=ODBC;")

    repo.clear_exit(15)
    sql, params = cursor.execute.call_args[0]
    assert "UPDATE" in sql
    assert "hora_salida = NULL" in sql
    assert "confirmacion = 0" in sql
    assert "WHERE ID = ?" in sql
    assert params == (15,)
    conn.commit.assert_called_once()


def test_confirm_expired_exits_returns_rowcount(mock_odbc):
    _, conn, cursor = mock_odbc
    now = datetime(2026, 5, 1, 12, 0, 0)
    cursor.rowcount = 3
    repo = SqlServerRepository("Driver=ODBC;")

    count = repo.confirm_expired_exits(now, 900)
    assert count == 3
    sql, params = cursor.execute.call_args[0]
    assert "UPDATE" in sql
    assert "confirmacion = 1" in sql
    assert "confirmacion = 0" in sql
    assert "hora_salida IS NOT NULL" in sql
    assert "DATEDIFF(SECOND," in sql
    assert ">= ?" in sql
    assert params == (now, 900)
    conn.commit.assert_called_once()


def test_confirm_all_pending_exits_returns_rowcount(mock_odbc):
    _, conn, cursor = mock_odbc
    cursor.rowcount = 2
    repo = SqlServerRepository("Driver=ODBC;")

    count = repo.confirm_all_pending_exits()
    assert count == 2
    sql = cursor.execute.call_args[0][0]
    assert "UPDATE" in sql
    assert "confirmacion = 1" in sql
    assert "confirmacion = 0" in sql
    assert "hora_salida IS NOT NULL" in sql
    conn.commit.assert_called_once()


def test_get_known_plates(mock_odbc):
    _, conn, cursor = mock_odbc
    cursor.fetchall.return_value = [("AA123BB",), ("XYZ789",)]
    repo = SqlServerRepository("Driver=ODBC;")

    plates = repo.get_known_plates()
    assert plates == ["AA123BB", "XYZ789"]
    sql = cursor.execute.call_args[0][0]
    assert "patentes_conocidas" in sql
    assert "SELECT patente" in sql
    conn.commit.assert_called_once()


def test_upsert_known_plate_uses_merge(mock_odbc):
    _, conn, cursor = mock_odbc
    now = datetime(2026, 5, 1, 13, 0, 0)
    repo = SqlServerRepository("Driver=ODBC;")

    repo.upsert_known_plate("AA123BB", now)
    sql, params = cursor.execute.call_args[0]
    assert "MERGE" in sql
    assert "patentes_conocidas" in sql
    assert "WHEN MATCHED THEN" in sql
    assert "WHEN NOT MATCHED THEN" in sql
    assert "total_visitas" in sql
    assert "ultima_vez_vista" in sql
    assert params == ("AA123BB", now)
    conn.commit.assert_called_once()


def test_transaction_rolls_back_on_error(mock_odbc):
    _, conn, cursor = mock_odbc
    cursor.execute.side_effect = RuntimeError("db error")
    repo = SqlServerRepository("Driver=ODBC;")

    with pytest.raises(RuntimeError, match="db error"):
        repo.mark_exit(1, datetime(2026, 5, 1, 14, 0, 0))

    conn.rollback.assert_called_once()
    conn.commit.assert_not_called()
    cursor.close.assert_called_once()


def test_broken_connection_on_rollback_triggers_reconnect(mocker):
    conn1 = MagicMock()
    conn1.closed = False
    cursor1 = MagicMock()
    cursor1.execute.side_effect = RuntimeError("connection lost")
    conn1.cursor.return_value = cursor1
    conn1.rollback.side_effect = RuntimeError("cannot rollback closed conn")

    conn2 = MagicMock()
    conn2.closed = False
    cursor2 = MagicMock()
    cursor2.fetchone.return_value = None
    conn2.cursor.return_value = cursor2

    connect = mocker.patch("src.repository.pyodbc.connect", side_effect=[conn1, conn2])
    repo = SqlServerRepository("Driver=ODBC;")

    with pytest.raises(RuntimeError, match="connection lost"):
        repo.get_open_stay()

    assert repo.get_open_stay() is None
    assert connect.call_count == 2


def test_pyodbc_error_resets_connection_even_when_rollback_succeeds(mocker):
    conn1 = MagicMock()
    conn1.closed = False
    cursor1 = MagicMock()
    cursor1.execute.side_effect = pyodbc.OperationalError("08S01", "Communication link failure")
    conn1.cursor.return_value = cursor1
    conn1.rollback.return_value = None  # rollback does not raise

    conn2 = MagicMock()
    conn2.closed = False
    cursor2 = MagicMock()
    cursor2.fetchone.return_value = None
    conn2.cursor.return_value = cursor2

    connect = mocker.patch("src.repository.pyodbc.connect", side_effect=[conn1, conn2])
    repo = SqlServerRepository("Driver=ODBC;")

    with pytest.raises(pyodbc.OperationalError):
        repo.get_open_stay()

    conn1.rollback.assert_called_once()
    conn1.close.assert_called_once()
    assert repo._conn is None

    assert repo.get_open_stay() is None
    assert connect.call_count == 2


def test_ensure_connection_reconnects_when_ping_fails(mocker):
    conn1 = MagicMock()
    conn1.closed = False
    first_cursor = MagicMock()
    first_cursor.fetchone.return_value = None
    ping_cursor = MagicMock()
    ping_cursor.execute.side_effect = pyodbc.OperationalError("08S01", "10054 forcibly closed")
    conn1.cursor.side_effect = [first_cursor, ping_cursor]

    conn2 = MagicMock()
    conn2.closed = False
    second_cursor = MagicMock()
    second_cursor.fetchone.return_value = None
    conn2.cursor.return_value = second_cursor

    connect = mocker.patch("src.repository.pyodbc.connect", side_effect=[conn1, conn2])
    mocker.patch("src.repository.time.monotonic", side_effect=[0.0, 0.0, 15.0, 15.0, 15.0])
    repo = SqlServerRepository("Driver=ODBC;", idle_ping_seconds=10.0)

    assert repo.get_open_stay() is None
    assert connect.call_count == 1

    # After >= 10s idle, pings conn1, detects 08S01, closes conn1, and reconnects on conn2
    assert repo.get_open_stay() is None
    conn1.close.assert_called_once()
    assert connect.call_count == 2


def test_ensure_connection_skips_ping_within_idle_window(mocker):
    conn = MagicMock()
    conn.closed = False
    cursor = MagicMock()
    cursor.fetchone.return_value = None
    conn.cursor.return_value = cursor

    mocker.patch("src.repository.pyodbc.connect", return_value=conn)
    mocker.patch("src.repository.time.monotonic", side_effect=[100.0, 100.1, 100.2, 100.3])
    repo = SqlServerRepository("Driver=ODBC;", idle_ping_seconds=10.0)

    assert repo.get_open_stay() is None
    assert repo.get_open_stay() is None
    # Only 2 cursors opened (one per query); no SELECT 1 ping was sent
    assert conn.cursor.call_count == 2
