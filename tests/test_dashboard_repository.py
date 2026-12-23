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
    ThresholdConfig,
    check_model_plate_sync,
    compute_wait_status,
)


def _mock_connect(monkeypatch: pytest.MonkeyPatch, cursor: MagicMock) -> MagicMock:
    conn = MagicMock()
    conn.cursor.return_value = cursor
    connect = MagicMock(return_value=conn)
    monkeypatch.setattr(pyodbc, "connect", connect)
    return connect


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
    assert "[config]" in sql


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


def test_rejects_invalid_table_name():
    with pytest.raises(ValueError):
        DashboardRepository("Driver=ODBC;", config_table="config; DROP TABLE x")


def test_list_recent_stays_uses_pagination(monkeypatch):
    cursor = MagicMock()
    t1 = datetime(2026, 12, 22, 11, 0, 0)
    t2 = datetime(2026, 12, 22, 10, 0, 0)
    cursor.fetchall.return_value = [
        (6, "AF894FH", t1, datetime(2026, 12, 22, 11, 30, 0)),
        (5, "AF894FG", t2, None),
    ]
    _mock_connect(monkeypatch, cursor)

    repo = DashboardRepository("Driver=ODBC;Server=localhost;")
    stays = repo.list_recent_stays(limit=20, offset=20)
    sql, params = cursor.execute.call_args[0]
    assert "CASE WHEN" not in sql
    assert "ORDER BY hora_llegada DESC, ID DESC" in sql
    assert "OFFSET ? ROWS FETCH NEXT ? ROWS ONLY" in sql
    assert params == (20, 20)
    assert len(stays) == 2
    assert stays[0].id == 6

    cursor.fetchone.return_value = (47,)
    assert repo.count_stays() == 47


def test_update_stay_times_validates_and_updates(monkeypatch):
    cursor = MagicMock()
    cursor.rowcount = 1
    connect = _mock_connect(monkeypatch, cursor)
    repo = DashboardRepository("Driver=ODBC;Server=localhost;")

    t_in = datetime(2026, 12, 22, 10, 0, 0)
    t_out = datetime(2026, 12, 22, 10, 45, 0)

    with pytest.raises(ValueError):
        repo.update_stay_times(5, t_out, t_in)
    connect.assert_not_called()

    assert repo.update_stay_times(5, t_in, t_out) is True
    sql, params = cursor.execute.call_args[0]
    assert "UPDATE [despachos_camiones]" in sql
    assert params == (t_in, t_out, 1, 5)

    assert repo.update_stay_times(5, t_in, None) is True
    _, params_open = cursor.execute.call_args[0]
    assert params_open == (t_in, None, 0, 5)

    cursor.rowcount = 0
    assert repo.update_stay_times(999, t_in, t_out) is False
