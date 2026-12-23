"""Thread-safe SQL Server repository and helpers for the Andon dashboard."""

from __future__ import annotations

from collections.abc import Generator, Iterable
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import pyodbc
import structlog

from src.model_io import load_metadata
from src.repository import _validate_table_name

logger = structlog.get_logger(__name__)

DEFAULT_YELLOW_MINUTES = 30
DEFAULT_RED_MINUTES = 60

WaitStatus = Literal["idle", "green", "yellow", "red"]
SyncState = Literal["ok", "mismatch", "unavailable"]


@dataclass(frozen=True)
class ThresholdConfig:
    """Wait-time traffic-light thresholds in minutes."""

    yellow_minutes: int
    red_minutes: int


@dataclass(frozen=True)
class DashboardStay:
    """Truck stay record as displayed in the dashboard (ignores `confirmacion`)."""

    id: int
    patente: str
    hora_llegada: datetime
    hora_salida: datetime | None


@dataclass(frozen=True)
class ModelSyncStatus:
    """Comparison result between valid plates in DB and trained model metadata."""

    status: SyncState
    missing_in_model: list[str]
    extra_in_model: list[str]
    error: str | None = None


def compute_wait_status(
    elapsed_seconds: float | None,
    thresholds: ThresholdConfig,
) -> WaitStatus:
    """Classify elapsed wait time into idle/green/yellow/red against thresholds."""
    if elapsed_seconds is None:
        return "idle"
    if elapsed_seconds >= thresholds.red_minutes * 60:
        return "red"
    if elapsed_seconds >= thresholds.yellow_minutes * 60:
        return "yellow"
    return "green"


def check_model_plate_sync(
    valid_plates: Iterable[str],
    metadata_path: str | Path,
) -> ModelSyncStatus:
    """Compare configured valid plates against the classes stored in model metadata."""
    try:
        metadata = load_metadata(metadata_path)
    except Exception as exc:
        logger.warning(
            "dashboard_model_metadata_unavailable",
            path=str(metadata_path),
            error=str(exc),
        )
        return ModelSyncStatus(
            status="unavailable",
            missing_in_model=[],
            extra_in_model=[],
            error=str(exc),
        )

    db_plates = set(valid_plates)
    model_plates = {cls for cls in metadata.classes if cls != metadata.none_class}
    missing_in_model = sorted(db_plates - model_plates)
    extra_in_model = sorted(model_plates - db_plates)
    if missing_in_model or extra_in_model:
        return ModelSyncStatus(
            status="mismatch",
            missing_in_model=missing_in_model,
            extra_in_model=extra_in_model,
        )
    return ModelSyncStatus(
        status="ok",
        missing_in_model=[],
        extra_in_model=[],
    )


class DashboardRepository:
    """Short-lived connection SQL Server repository safe for concurrent web requests."""

    def __init__(
        self,
        connection_str: str,
        dispatch_table: str = "despachos_camiones",
        plates_table: str = "patentes",
        config_table: str = "config",
    ) -> None:
        self._connection_str = connection_str
        self._dispatch_table = _validate_table_name(dispatch_table)
        self._plates_table = _validate_table_name(plates_table)
        self._config_table = _validate_table_name(config_table)

    @contextmanager
    def _cursor(self, *, commit: bool = False) -> Generator[pyodbc.Cursor, None, None]:
        conn = pyodbc.connect(self._connection_str, autocommit=False)
        cursor: pyodbc.Cursor | None = None
        try:
            cursor = conn.cursor()
            yield cursor
            if commit:
                conn.commit()
        except Exception:
            if commit:
                with suppress(Exception):
                    conn.rollback()
            raise
        finally:
            if cursor is not None:
                with suppress(Exception):
                    cursor.close()
            with suppress(Exception):
                conn.close()

    def get_active_stay(self) -> DashboardStay | None:
        """Return the latest stay with `hora_salida IS NULL`, ignoring `confirmacion`."""
        sql = (
            f"SELECT TOP 1 ID, patente, hora_llegada, hora_salida "
            f"FROM [{self._dispatch_table}] "
            f"WHERE hora_salida IS NULL "
            f"ORDER BY hora_llegada DESC, ID DESC"
        )
        with self._cursor() as cursor:
            cursor.execute(sql)
            row = cursor.fetchone()
        if row is None:
            return None
        return DashboardStay(
            id=int(row[0]),
            patente=str(row[1]),
            hora_llegada=row[2],
            hora_salida=row[3],
        )

    def get_stays_since(self, since: datetime) -> list[DashboardStay]:
        """Return stays arriving at or after `since`, newest first, ignoring `confirmacion`."""
        sql = (
            f"SELECT ID, patente, hora_llegada, hora_salida "
            f"FROM [{self._dispatch_table}] "
            f"WHERE hora_llegada >= ? "
            f"ORDER BY hora_llegada DESC, ID DESC"
        )
        with self._cursor() as cursor:
            cursor.execute(sql, (since,))
            rows = cursor.fetchall()
        return [
            DashboardStay(
                id=int(row[0]),
                patente=str(row[1]),
                hora_llegada=row[2],
                hora_salida=row[3],
            )
            for row in rows
        ]

    def get_thresholds(self) -> ThresholdConfig:
        """Return configured yellow/red thresholds, falling back to defaults if table is empty."""
        sql = (
            f"SELECT yellow_threshold_minutes, red_threshold_minutes "
            f"FROM [{self._config_table}] "
            f"WHERE id = 1"
        )
        with self._cursor() as cursor:
            cursor.execute(sql)
            row = cursor.fetchone()
        if row is None:
            logger.warning(
                "dashboard_thresholds_row_missing_using_defaults",
                table=self._config_table,
                yellow_minutes=DEFAULT_YELLOW_MINUTES,
                red_minutes=DEFAULT_RED_MINUTES,
            )
            return ThresholdConfig(
                yellow_minutes=DEFAULT_YELLOW_MINUTES,
                red_minutes=DEFAULT_RED_MINUTES,
            )
        return ThresholdConfig(yellow_minutes=int(row[0]), red_minutes=int(row[1]))

    def save_thresholds(self, yellow_minutes: int, red_minutes: int) -> None:
        """Validate and upsert threshold row `id = 1` in `dbo.config`."""
        if yellow_minutes <= 0:
            raise ValueError("El umbral amarillo debe ser mayor a 0 minutos.")
        if red_minutes <= yellow_minutes:
            raise ValueError("El umbral rojo debe ser mayor al umbral amarillo.")

        sql = (
            f"MERGE [{self._config_table}] AS target "
            f"USING (SELECT 1 AS id, ? AS yellow_m, ? AS red_m) AS source "
            f"ON (target.id = source.id) "
            f"WHEN MATCHED THEN "
            f"UPDATE SET yellow_threshold_minutes = source.yellow_m, "
            f"red_threshold_minutes = source.red_m "
            f"WHEN NOT MATCHED THEN "
            f"INSERT (id, yellow_threshold_minutes, red_threshold_minutes) "
            f"VALUES (source.id, source.yellow_m, source.red_m);"
        )
        with self._cursor(commit=True) as cursor:
            cursor.execute(sql, (yellow_minutes, red_minutes))

    def list_plates(self) -> list[str]:
        """Return all valid plates sorted alphabetically."""
        sql = f"SELECT patente FROM [{self._plates_table}] ORDER BY patente ASC"
        with self._cursor() as cursor:
            cursor.execute(sql)
            return [str(row[0]) for row in cursor.fetchall()]

    def list_recent_stays(self, limit: int = 20, offset: int = 0) -> list[DashboardStay]:
        """Return stays ordered newest first with simple SQL Server pagination."""
        if limit <= 0:
            raise ValueError("limit must be > 0")
        if offset < 0:
            raise ValueError("offset must be >= 0")
        sql = (
            f"SELECT ID, patente, hora_llegada, hora_salida "
            f"FROM [{self._dispatch_table}] "
            f"ORDER BY hora_llegada DESC, ID DESC "
            f"OFFSET ? ROWS FETCH NEXT ? ROWS ONLY"
        )
        with self._cursor() as cursor:
            cursor.execute(sql, (offset, limit))
            rows = cursor.fetchall()
        return [
            DashboardStay(
                id=int(row[0]),
                patente=str(row[1]),
                hora_llegada=row[2],
                hora_salida=row[3],
            )
            for row in rows
        ]

    def count_stays(self) -> int:
        """Return total number of stay rows for pagination."""
        sql = f"SELECT COUNT(*) FROM [{self._dispatch_table}]"
        with self._cursor() as cursor:
            cursor.execute(sql)
            row = cursor.fetchone()
        return int(row[0]) if row is not None and row[0] is not None else 0

    def update_stay_times(
        self,
        stay_id: int,
        hora_llegada: datetime,
        hora_salida: datetime | None,
    ) -> bool:
        """Manually adjust arrival/exit timestamps for an existing stay."""
        if hora_salida is not None and hora_salida < hora_llegada:
            raise ValueError("La hora de salida no puede ser anterior a la hora de llegada.")
        confirmed = 1 if hora_salida is not None else 0
        sql = (
            f"UPDATE [{self._dispatch_table}] "
            f"SET hora_llegada = ?, hora_salida = ?, confirmacion = ? "
            f"WHERE ID = ?"
        )
        with self._cursor(commit=True) as cursor:
            cursor.execute(sql, (hora_llegada, hora_salida, confirmed, stay_id))
            return int(cursor.rowcount) > 0
