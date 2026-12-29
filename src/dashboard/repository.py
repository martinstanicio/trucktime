"""Thread-safe SQL Server repository and helpers for the Andon dashboard."""

from __future__ import annotations

from collections.abc import Generator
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
    primer_secuencia: int = 0


@dataclass(frozen=True)
class PlateStats:
    """Aggregated visit statistics for a license plate."""

    patente: str
    visit_count: int
    last_arrival: datetime | None
    last_exit: datetime | None
    has_active_stay: bool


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


def load_model_plates(metadata_path: str | Path) -> list[str]:
    """Return sorted plate classes from the trained model metadata, excluding `none_class`."""
    try:
        metadata = load_metadata(metadata_path)
    except Exception as exc:
        logger.warning(
            "dashboard_model_metadata_unavailable",
            path=str(metadata_path),
            error=str(exc),
        )
        return []
    return sorted(cls for cls in metadata.classes if cls != metadata.none_class)


class DashboardRepository:
    """Short-lived connection SQL Server repository safe for concurrent web requests."""

    def __init__(
        self,
        connection_str: str,
        dispatch_table: str = "despachos_camiones",
        config_table: str = "config",
    ) -> None:
        self._connection_str = connection_str
        self._dispatch_table = _validate_table_name(dispatch_table)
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
            f"SELECT TOP 1 ID, patente, primer_secuencia, hora_llegada, hora_salida "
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
            primer_secuencia=int(row[2]) if row[2] is not None else 0,
            hora_llegada=row[3],
            hora_salida=row[4],
        )

    def get_stays_since(self, since: datetime) -> list[DashboardStay]:
        """Return stays arriving at or after `since`, newest first, ignoring `confirmacion`."""
        sql = (
            f"SELECT ID, patente, primer_secuencia, hora_llegada, hora_salida "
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
                primer_secuencia=int(row[2]) if row[2] is not None else 0,
                hora_llegada=row[3],
                hora_salida=row[4],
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

    def list_recent_stays(self, limit: int = 20, offset: int = 0) -> list[DashboardStay]:
        """Return stays ordered newest first with simple SQL Server pagination."""
        if limit <= 0:
            raise ValueError("limit must be > 0")
        if offset < 0:
            raise ValueError("offset must be >= 0")
        sql = (
            f"SELECT ID, patente, primer_secuencia, hora_llegada, hora_salida "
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
                primer_secuencia=int(row[2]) if row[2] is not None else 0,
                hora_llegada=row[3],
                hora_salida=row[4],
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

    def get_plate_stats(self) -> dict[str, PlateStats]:
        """Return aggregated visit counts and last visit timestamps grouped by plate."""
        sql = (
            f"SELECT UPPER(patente), COUNT(*), MAX(hora_llegada), MAX(hora_salida), "
            f"MAX(CASE WHEN hora_salida IS NULL THEN 1 ELSE 0 END) "
            f"FROM [{self._dispatch_table}] "
            f"GROUP BY UPPER(patente)"
        )
        with self._cursor() as cursor:
            cursor.execute(sql)
            rows = cursor.fetchall()
        stats: dict[str, PlateStats] = {}
        for row in rows:
            plate = str(row[0]).strip().upper()
            stats[plate] = PlateStats(
                patente=plate,
                visit_count=int(row[1]),
                last_arrival=row[2],
                last_exit=row[3],
                has_active_stay=bool(row[4]),
            )
        return stats

    def get_next_sequence(self) -> int:
        """Return the next default starting sequence (+24 mod 1000) or 0 if empty."""
        sql = (
            f"SELECT TOP 1 primer_secuencia "
            f"FROM [{self._dispatch_table}] "
            f"ORDER BY hora_llegada DESC, ID DESC"
        )
        with self._cursor() as cursor:
            cursor.execute(sql)
            row = cursor.fetchone()
        if row is not None and row[0] is not None:
            return (int(row[0]) + 24) % 1000
        return 0

    def create_stay(
        self,
        patente: str,
        primer_secuencia: int,
        hora_llegada: datetime,
        hora_salida: datetime | None,
    ) -> int:
        """Manually insert a new stay record and return its generated ID."""
        cleaned_plate = patente.strip().upper()
        if not cleaned_plate or len(cleaned_plate) > 7:
            raise ValueError("La patente debe tener entre 1 y 7 caracteres.")
        if not (0 <= primer_secuencia <= 999):
            raise ValueError("La primer secuencia debe estar entre 0 y 999.")
        if hora_salida is not None and hora_salida < hora_llegada:
            raise ValueError("La hora de salida no puede ser anterior a la hora de llegada.")
        confirmed = 1 if hora_salida is not None else 0
        sql = (
            f"SET NOCOUNT ON; "
            f"INSERT INTO [{self._dispatch_table}] "
            f"(patente, primer_secuencia, hora_llegada, hora_salida, confirmacion) "
            f"VALUES (?, ?, ?, ?, ?); "
            f"SELECT CAST(SCOPE_IDENTITY() AS BIGINT);"
        )
        with self._cursor(commit=True) as cursor:
            cursor.execute(
                sql,
                (cleaned_plate, primer_secuencia, hora_llegada, hora_salida, confirmed),
            )
            row = cursor.fetchone()
            if row is None or row[0] is None:
                raise RuntimeError("Failed to retrieve SCOPE_IDENTITY() for stay")
            return int(row[0])

    def update_stay(
        self,
        stay_id: int,
        patente: str,
        primer_secuencia: int,
        hora_llegada: datetime,
        hora_salida: datetime | None,
    ) -> bool:
        """Manually update editable fields for an existing stay."""
        cleaned_plate = patente.strip().upper()
        if not cleaned_plate or len(cleaned_plate) > 7:
            raise ValueError("La patente debe tener entre 1 y 7 caracteres.")
        if not (0 <= primer_secuencia <= 999):
            raise ValueError("La primer secuencia debe estar entre 0 y 999.")
        if hora_salida is not None and hora_salida < hora_llegada:
            raise ValueError("La hora de salida no puede ser anterior a la hora de llegada.")
        confirmed = 1 if hora_salida is not None else 0
        sql = (
            f"UPDATE [{self._dispatch_table}] "
            f"SET patente = ?, primer_secuencia = ?, hora_llegada = ?, "
            f"hora_salida = ?, confirmacion = ? "
            f"WHERE ID = ?"
        )
        with self._cursor(commit=True) as cursor:
            cursor.execute(
                sql,
                (cleaned_plate, primer_secuencia, hora_llegada, hora_salida, confirmed, stay_id),
            )
            return int(cursor.rowcount) > 0

    def delete_stay(self, stay_id: int) -> bool:
        """Delete an existing stay record by ID."""
        sql = f"DELETE FROM [{self._dispatch_table}] WHERE ID = ?"
        with self._cursor(commit=True) as cursor:
            cursor.execute(sql, (stay_id,))
            return int(cursor.rowcount) > 0
