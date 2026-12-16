"""SQL Server 2023 repository for dispatch stays and known plates."""

from __future__ import annotations

import re
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

import pyodbc

_VALID_TABLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")


def _validate_table_name(table_name: str) -> str:
    """Validate SQL identifier against strict alphanumeric/underscore pattern."""
    if not _VALID_TABLE_NAME.match(table_name):
        raise ValueError(
            f"Invalid SQL table name {table_name!r}; expected ^[A-Za-z_][A-Za-z0-9_]*$"
        )
    return table_name


@dataclass
class StayRecord:
    """Represents a single truck stay row from the dispatch table."""

    id: int
    patente: str
    hora_llegada: datetime
    hora_salida: datetime | None
    confirmacion: bool


def _row_to_stay_record(row: Sequence[Any] | pyodbc.Row) -> StayRecord:
    """Map a 5-column query result row to a StayRecord."""
    return StayRecord(
        id=int(row[0]),
        patente=str(row[1]),
        hora_llegada=row[2],
        hora_salida=row[3],
        confirmacion=bool(row[4]),
    )


@runtime_checkable
class DispatchRepository(Protocol):
    """Persistence contract for truck stays and recognized license plates."""

    def get_open_stay(self) -> StayRecord | None: ...

    def get_reversible_exit(
        self, patente: str, now: datetime, confirmation_seconds: int
    ) -> StayRecord | None: ...

    def insert_arrival(self, patente: str, now: datetime) -> int: ...

    def mark_exit(self, stay_id: int, now: datetime, confirmed: bool = False) -> None: ...

    def clear_exit(self, stay_id: int) -> None: ...

    def confirm_expired_exits(self, now: datetime, confirmation_seconds: int) -> int: ...

    def confirm_all_pending_exits(self) -> int: ...

    def get_known_plates(self) -> list[str]: ...

    def upsert_known_plate(self, patente: str, now: datetime) -> None: ...


class SqlServerRepository:
    """Microsoft SQL Server 2023 repository backed by `pyodbc`."""

    def __init__(
        self,
        connection_str: str,
        dispatch_table: str = "despachos_camiones",
        known_plates_table: str = "patentes_conocidas",
        idle_ping_seconds: float = 10.0,
    ) -> None:
        self._connection_str = connection_str
        self._dispatch_table = _validate_table_name(dispatch_table)
        self._known_plates_table = _validate_table_name(known_plates_table)
        self._idle_ping_seconds = idle_ping_seconds
        self._conn: pyodbc.Connection | None = None
        self._last_used_at: float | None = None

    def _ensure_connection(self) -> pyodbc.Connection:
        if self._conn is not None and getattr(self._conn, "closed", False) is not True:
            idle_elapsed = (
                self._idle_ping_seconds
                if self._last_used_at is None
                else time.monotonic() - self._last_used_at
            )
            if idle_elapsed < self._idle_ping_seconds:
                return self._conn

            ping_cursor: pyodbc.Cursor | None = None
            try:
                ping_cursor = self._conn.cursor()
                ping_cursor.execute("SELECT 1")
                self._last_used_at = time.monotonic()
                return self._conn
            except pyodbc.Error:
                with suppress(Exception):
                    self._conn.close()
                self._conn = None
                self._last_used_at = None
            finally:
                if ping_cursor is not None:
                    with suppress(Exception):
                        ping_cursor.close()

        self._conn = pyodbc.connect(self._connection_str, autocommit=False)
        self._last_used_at = time.monotonic()
        return self._conn

    @contextmanager
    def _transaction(self) -> Generator[pyodbc.Cursor, None, None]:
        conn = self._ensure_connection()
        cursor: pyodbc.Cursor | None = None
        try:
            cursor = conn.cursor()
            yield cursor
            conn.commit()
            self._last_used_at = time.monotonic()
        except Exception as exc:
            rollback_failed = False
            try:
                conn.rollback()
            except Exception:
                rollback_failed = True
            if isinstance(exc, pyodbc.Error) or rollback_failed:
                # Broken/closed/ODBC-errored connection: drop it so the next call reconnects.
                with suppress(Exception):
                    conn.close()
                self._conn = None
            raise
        finally:
            if cursor is not None:
                with suppress(Exception):
                    cursor.close()

    def close(self) -> None:
        """Close the active database connection if open."""
        if self._conn is not None:
            try:
                if getattr(self._conn, "closed", False) is not True:
                    self._conn.close()
            finally:
                self._conn = None
                self._last_used_at = None

    def __enter__(self) -> SqlServerRepository:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def get_open_stay(self) -> StayRecord | None:
        """Return the latest active (unexited) stay, or None if bay is empty."""
        sql = (
            f"SELECT TOP 1 ID, patente, hora_llegada, hora_salida, confirmacion "
            f"FROM [{self._dispatch_table}] "
            f"WHERE confirmacion = 0 AND hora_salida IS NULL "
            f"ORDER BY hora_llegada DESC, ID DESC"
        )
        with self._transaction() as cursor:
            cursor.execute(sql)
            row = cursor.fetchone()
        return _row_to_stay_record(row) if row is not None else None

    def get_reversible_exit(
        self, patente: str, now: datetime, confirmation_seconds: int
    ) -> StayRecord | None:
        """Return a recent unconfirmed exit for `patente` if still reversible."""
        sql = (
            f"SELECT TOP 1 d.ID, d.patente, d.hora_llegada, d.hora_salida, d.confirmacion "
            f"FROM [{self._dispatch_table}] AS d "
            f"WHERE d.patente = ? "
            f"AND d.confirmacion = 0 "
            f"AND d.hora_salida IS NOT NULL "
            f"AND DATEDIFF(SECOND, d.hora_salida, ?) < ? "
            f"AND NOT EXISTS ("
            f"SELECT 1 FROM [{self._dispatch_table}] AS newer "
            f"WHERE newer.ID <> d.ID "
            f"AND (newer.hora_llegada > d.hora_salida OR newer.ID > d.ID)"
            f") "
            f"ORDER BY d.hora_salida DESC, d.ID DESC"
        )
        with self._transaction() as cursor:
            cursor.execute(sql, (patente, now, confirmation_seconds))
            row = cursor.fetchone()
        return _row_to_stay_record(row) if row is not None else None

    def insert_arrival(self, patente: str, now: datetime) -> int:
        """Insert a new truck arrival and return its generated ID."""
        # SET NOCOUNT ON keeps SELECT SCOPE_IDENTITY() as the first result set.
        sql = (
            f"SET NOCOUNT ON; "
            f"INSERT INTO [{self._dispatch_table}] "
            f"(patente, hora_llegada, hora_salida, confirmacion) "
            f"VALUES (?, ?, NULL, 0); "
            f"SELECT CAST(SCOPE_IDENTITY() AS BIGINT);"
        )
        with self._transaction() as cursor:
            cursor.execute(sql, (patente, now))
            row = cursor.fetchone()
            if row is None or row[0] is None:
                raise RuntimeError("Failed to retrieve SCOPE_IDENTITY() for arrival")
            return int(row[0])

    def mark_exit(self, stay_id: int, now: datetime, confirmed: bool = False) -> None:
        """Record an exit timestamp and optional immediate confirmation for a stay."""
        sql = f"UPDATE [{self._dispatch_table}] SET hora_salida = ?, confirmacion = ? WHERE ID = ?"
        with self._transaction() as cursor:
            cursor.execute(sql, (now, 1 if confirmed else 0, stay_id))

    def clear_exit(self, stay_id: int) -> None:
        """Revert a pending exit when the same truck returns within grace period."""
        sql = (
            f"UPDATE [{self._dispatch_table}] SET hora_salida = NULL, confirmacion = 0 WHERE ID = ?"
        )
        with self._transaction() as cursor:
            cursor.execute(sql, (stay_id,))

    def confirm_expired_exits(self, now: datetime, confirmation_seconds: int) -> int:
        """Confirm unconfirmed exits whose grace window has elapsed."""
        sql = (
            f"UPDATE [{self._dispatch_table}] "
            f"SET confirmacion = 1 "
            f"WHERE confirmacion = 0 "
            f"AND hora_salida IS NOT NULL "
            f"AND DATEDIFF(SECOND, hora_salida, ?) >= ?"
        )
        with self._transaction() as cursor:
            cursor.execute(sql, (now, confirmation_seconds))
            return int(cursor.rowcount)

    def confirm_all_pending_exits(self) -> int:
        """Confirm all unconfirmed exits immediately (e.g., on shutdown)."""
        sql = (
            f"UPDATE [{self._dispatch_table}] "
            f"SET confirmacion = 1 "
            f"WHERE confirmacion = 0 "
            f"AND hora_salida IS NOT NULL"
        )
        with self._transaction() as cursor:
            cursor.execute(sql)
            return int(cursor.rowcount)

    def get_known_plates(self) -> list[str]:
        """Return all stored license plates from the known-plates table."""
        sql = f"SELECT patente FROM [{self._known_plates_table}] ORDER BY patente ASC"
        with self._transaction() as cursor:
            cursor.execute(sql)
            return [str(row[0]) for row in cursor.fetchall()]

    def upsert_known_plate(self, patente: str, now: datetime) -> None:
        """Insert a known plate or increment its visit count and last-seen time."""
        sql = (
            f"MERGE [{self._known_plates_table}] WITH (HOLDLOCK) AS target "
            f"USING (SELECT ? AS patente, ? AS ultima_vez_vista) AS source "
            f"ON target.patente = source.patente "
            f"WHEN MATCHED THEN "
            f"UPDATE SET total_visitas = target.total_visitas + 1, "
            f"ultima_vez_vista = source.ultima_vez_vista "
            f"WHEN NOT MATCHED THEN "
            f"INSERT (patente, total_visitas, ultima_vez_vista) "
            f"VALUES (source.patente, 1, source.ultima_vez_vista);"
        )
        with self._transaction() as cursor:
            cursor.execute(sql, (patente, now))
