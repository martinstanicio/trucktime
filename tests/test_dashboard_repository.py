"""Unit tests for DashboardRepository, plate normalization, and model sync check."""

from __future__ import annotations

import json
from datetime import datetime
from unittest.mock import MagicMock

import pyodbc
import pytest

from src.dashboard.repository import (
    DashboardRepository,
    DashboardStay,
    DuplicatePlateError,
    ThresholdConfig,
    check_model_plate_sync,
    compute_wait_status,
    normalize_plate,
)


def _mock_connect(monkeypatch: pytest.MonkeyPatch, cursor: MagicMock) -> MagicMock:
    conn = MagicMock()
    conn.cursor.return_value = cursor
    connect = MagicMock(return_value=conn)
    monkeypatch.setattr(pyodbc, "connect", connect)
    return connect


def test_normalize_plate_accepts_and_normalizes():
    assert normalize_plate(" af894fg ") == "AF894FG"
    assert normalize_plate("klm482") == "KLM482"


@pytest.mark.parametrize("raw", ["", "   ", "AF894FG1", "AF-894F", "AF 894"])
def test_normalize_plate_rejects_invalid(raw: str):
    with pytest.raises(ValueError):
        normalize_plate(raw)


def test_compute_wait_status_boundaries():
    thresholds = ThresholdConfig(yellow_minutes=30, red_minutes=60)
    assert compute_wait_status(None, thresholds) == "idle"
    assert compute_wait_status(0, thresholds) == "green"
    assert compute_wait_status(1799, thresholds) == "green"
    assert compute_wait_status(1800, thresholds) == "yellow"
    assert compute_wait_status(3599, thresholds) == "yellow"
    assert compute_wait_status(3600, thresholds) == "red"
    assert compute_wait_status(7200, thresholds) == "red"


def test_check_model_plate_sync_ok(tmp_path):
    meta_path = tmp_path / "plate_classifier.json"
    meta_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "architecture": "resnet18",
                "classes": ["NONE", "AF894FG", "AF894FH"],
                "none_class": "NONE",
                "input_width": 640,
                "input_height": 180,
            }
        ),
        encoding="utf-8",
    )
    status = check_model_plate_sync(["AF894FG", "AF894FH"], meta_path)
    assert status.status == "ok"
    assert status.missing_in_model == []
    assert status.extra_in_model == []
    assert status.error is None


def test_check_model_plate_sync_mismatch(tmp_path):
    meta_path = tmp_path / "plate_classifier.json"
    meta_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "architecture": "resnet18",
                "classes": ["NONE", "AF894FG", "AF894FK"],
                "none_class": "NONE",
                "input_width": 640,
                "input_height": 180,
            }
        ),
        encoding="utf-8",
    )
    status = check_model_plate_sync(["AF894FG", "AF894FZ"], meta_path)
    assert status.status == "mismatch"
    assert status.missing_in_model == ["AF894FZ"]
    assert status.extra_in_model == ["AF894FK"]


def test_check_model_plate_sync_unavailable_when_missing_or_invalid_json(tmp_path):
    missing = check_model_plate_sync(["AF894FG"], tmp_path / "missing.json")
    assert missing.status == "unavailable"
    assert missing.error

    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    corrupt = check_model_plate_sync(["AF894FG"], corrupt_path)
    assert corrupt.status == "unavailable"
    assert corrupt.error


def test_get_thresholds_falls_back_when_empty(monkeypatch):
    cursor = MagicMock()
    cursor.fetchone.return_value = None
    _mock_connect(monkeypatch, cursor)

    repo = DashboardRepository("Driver=ODBC;Server=localhost;")
    assert repo.get_thresholds() == ThresholdConfig(yellow_minutes=30, red_minutes=60)


def test_get_thresholds_reads_row(monkeypatch):
    cursor = MagicMock()
    cursor.fetchone.return_value = (20, 45)
    _mock_connect(monkeypatch, cursor)

    repo = DashboardRepository("Driver=ODBC;Server=localhost;")
    assert repo.get_thresholds() == ThresholdConfig(yellow_minutes=20, red_minutes=45)


def test_save_thresholds_validates_bounds(monkeypatch):
    cursor = MagicMock()
    connect = _mock_connect(monkeypatch, cursor)
    repo = DashboardRepository("Driver=ODBC;Server=localhost;")

    with pytest.raises(ValueError):
        repo.save_thresholds(0, 30)
    with pytest.raises(ValueError):
        repo.save_thresholds(30, 30)
    with pytest.raises(ValueError):
        repo.save_thresholds(45, 20)
    connect.assert_not_called()

    repo.save_thresholds(25, 50)
    connect.assert_called_once()
    sql = cursor.execute.call_args[0][0]
    assert "MERGE" in sql.upper()
    assert "TruckTime" in sql


def test_get_active_stay_ignores_confirmacion_column(monkeypatch):
    cursor = MagicMock()
    arrived = datetime(2026, 12, 22, 8, 14, 22)
    cursor.fetchone.return_value = (7, "AF894FG", arrived, None)
    _mock_connect(monkeypatch, cursor)

    repo = DashboardRepository("Driver=ODBC;Server=localhost;")
    stay = repo.get_active_stay()

    sql = cursor.execute.call_args[0][0]
    assert "confirmacion" not in sql.lower()
    assert "hora_salida IS NULL" in sql
    assert stay == DashboardStay(id=7, patente="AF894FG", hora_llegada=arrived, hora_salida=None)


def test_get_stays_since_ignores_confirmacion_column(monkeypatch):
    cursor = MagicMock()
    t1 = datetime(2026, 12, 22, 8, 14, 22)
    t2 = datetime(2026, 12, 22, 6, 50, 10)
    t3 = datetime(2026, 12, 22, 7, 58, 44)
    cursor.fetchall.return_value = [
        (7, "AF894FG", t1, None),
        (6, "AF894FM", t2, t3),
    ]
    _mock_connect(monkeypatch, cursor)

    repo = DashboardRepository("Driver=ODBC;Server=localhost;")
    since = datetime(2026, 12, 21, 9, 0, 0)
    stays = repo.get_stays_since(since)

    sql, params = cursor.execute.call_args[0]
    assert "confirmacion" not in sql.lower()
    assert "hora_llegada >= ?" in sql
    assert "ORDER BY hora_llegada DESC" in sql
    assert params == (since,)
    assert len(stays) == 2
    assert stays[0].patente == "AF894FG"
    assert stays[1].hora_salida == t3


def test_add_plate_raises_duplicate_on_integrity_error(monkeypatch):
    cursor = MagicMock()
    cursor.execute.side_effect = pyodbc.IntegrityError("23000", "Violation of PRIMARY KEY")
    _mock_connect(monkeypatch, cursor)

    repo = DashboardRepository("Driver=ODBC;Server=localhost;")
    with pytest.raises(DuplicatePlateError):
        repo.add_plate("af894fg")


def test_delete_plate_returns_bool(monkeypatch):
    cursor = MagicMock()
    cursor.rowcount = 1
    _mock_connect(monkeypatch, cursor)
    repo = DashboardRepository("Driver=ODBC;Server=localhost;")
    assert repo.delete_plate("af894fg") is True

    cursor.rowcount = 0
    assert repo.delete_plate("ZZ999ZZ") is False


def test_rejects_invalid_table_name():
    with pytest.raises(ValueError):
        DashboardRepository("Driver=ODBC;", config_table="TruckTime; DROP TABLE x")
