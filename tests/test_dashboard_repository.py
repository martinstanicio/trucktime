"""Unit tests for DashboardRepository and model plate loading."""

from __future__ import annotations

import json
from datetime import datetime
from unittest.mock import MagicMock

import pyodbc
import pytest

from src.dashboard.repository import (
    DashboardRepository,
    DashboardStay,
    PlateStats,
    ThresholdConfig,
    compute_wait_status,
    load_model_plates,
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


def test_load_model_plates_sorted_and_excludes_none(tmp_path):
    meta_path = tmp_path / "plate_classifier.json"
    meta_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "architecture": "resnet18",
                "classes": ["NONE", "AF894FH", "AF894FG"],
                "none_class": "NONE",
                "input_width": 640,
                "input_height": 180,
            }
        ),
        encoding="utf-8",
    )
    assert load_model_plates(meta_path) == ["AF894FG", "AF894FH"]


def test_load_model_plates_returns_empty_when_missing_or_invalid_json(tmp_path):
    assert load_model_plates(tmp_path / "missing.json") == []

    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    assert load_model_plates(corrupt_path) == []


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
    cursor.fetchone.return_value = (7, "AF894FG", 48, arrived, None)
    _mock_connect(monkeypatch, cursor)

    repo = DashboardRepository("Driver=ODBC;Server=localhost;")
    stay = repo.get_active_stay()

    sql = cursor.execute.call_args[0][0]
    assert "confirmacion" not in sql.lower()
    assert "primer_secuencia" in sql
    assert "hora_salida IS NULL" in sql
    assert stay == DashboardStay(
        id=7,
        patente="AF894FG",
        primer_secuencia=48,
        hora_llegada=arrived,
        hora_salida=None,
    )


def test_get_stays_since_ignores_confirmacion_column(monkeypatch):
    cursor = MagicMock()
    t1 = datetime(2026, 12, 22, 8, 14, 22)
    t2 = datetime(2026, 12, 22, 6, 50, 10)
    t3 = datetime(2026, 12, 22, 7, 58, 44)
    cursor.fetchall.return_value = [
        (7, "AF894FG", 24, t1, None),
        (6, "AF894FM", 0, t2, t3),
    ]
    _mock_connect(monkeypatch, cursor)

    repo = DashboardRepository("Driver=ODBC;Server=localhost;")
    since = datetime(2026, 12, 21, 9, 0, 0)
    stays = repo.get_stays_since(since)

    sql, params = cursor.execute.call_args[0]
    assert "confirmacion" not in sql.lower()
    assert "primer_secuencia" in sql
    assert "hora_llegada >= ?" in sql
    assert "ORDER BY hora_llegada DESC" in sql
    assert params == (since,)
    assert len(stays) == 2
    assert stays[0].patente == "AF894FG"
    assert stays[0].primer_secuencia == 24
    assert stays[1].hora_salida == t3
    assert stays[1].primer_secuencia == 0


def test_rejects_invalid_table_name():
    with pytest.raises(ValueError):
        DashboardRepository("Driver=ODBC;", config_table="config; DROP TABLE x")


def test_list_recent_stays_uses_pagination(monkeypatch):
    cursor = MagicMock()
    t1 = datetime(2026, 12, 22, 11, 0, 0)
    t2 = datetime(2026, 12, 22, 10, 0, 0)
    cursor.fetchall.return_value = [
        (6, "AF894FH", 997, t1, datetime(2026, 12, 22, 11, 30, 0)),
        (5, "AF894FG", 973, t2, None),
    ]
    _mock_connect(monkeypatch, cursor)

    repo = DashboardRepository("Driver=ODBC;Server=localhost;")
    stays = repo.list_recent_stays(limit=20, offset=20)
    sql, params = cursor.execute.call_args[0]
    assert "CASE WHEN" not in sql
    assert "primer_secuencia" in sql
    assert "ORDER BY hora_llegada DESC, ID DESC" in sql
    assert "OFFSET ? ROWS FETCH NEXT ? ROWS ONLY" in sql
    assert params == (20, 20)
    assert len(stays) == 2
    assert stays[0].id == 6
    assert stays[0].primer_secuencia == 997

    cursor.fetchone.return_value = (47,)
    assert repo.count_stays() == 47


def test_update_stay_validates_and_updates(monkeypatch):
    cursor = MagicMock()
    cursor.rowcount = 1
    connect = _mock_connect(monkeypatch, cursor)
    repo = DashboardRepository("Driver=ODBC;Server=localhost;")

    t_in = datetime(2026, 12, 22, 10, 0, 0)
    t_out = datetime(2026, 12, 22, 10, 45, 0)

    with pytest.raises(ValueError):
        repo.update_stay(5, "   ", 0, t_in, t_out)
    with pytest.raises(ValueError):
        repo.update_stay(5, "TOOLONG8", 0, t_in, t_out)
    with pytest.raises(ValueError):
        repo.update_stay(5, "ZZ999ZZ", -1, t_in, t_out)
    with pytest.raises(ValueError):
        repo.update_stay(5, "ZZ999ZZ", 1000, t_in, t_out)
    with pytest.raises(ValueError):
        repo.update_stay(5, "ZZ999ZZ", 0, t_out, t_in)
    connect.assert_not_called()

    # Any plate (not only model plates) is accepted and normalized to uppercase
    assert repo.update_stay(5, " zz999zz ", 997, t_in, t_out) is True
    sql, params = cursor.execute.call_args[0]
    assert "UPDATE [despachos_camiones]" in sql
    assert params == ("ZZ999ZZ", 997, t_in, t_out, 1, 5)

    assert repo.update_stay(5, "AF894FG", 0, t_in, None) is True
    _, params_open = cursor.execute.call_args[0]
    assert params_open == ("AF894FG", 0, t_in, None, 0, 5)

    cursor.rowcount = 0
    assert repo.update_stay(999, "AF894FG", 24, t_in, t_out) is False


def test_get_plate_stats_groups_by_plate(monkeypatch):
    cursor = MagicMock()
    t1 = datetime(2026, 12, 22, 10, 0, 0)
    t2 = datetime(2026, 12, 22, 10, 40, 0)
    cursor.fetchall.return_value = [
        ("af894fg", 5, t1, t2, 0),
        ("AF894FH", 2, t1, None, 1),
    ]
    _mock_connect(monkeypatch, cursor)

    repo = DashboardRepository("Driver=ODBC;Server=localhost;")
    stats = repo.get_plate_stats()

    sql = cursor.execute.call_args[0][0]
    assert "GROUP BY UPPER(patente)" in sql
    assert stats == {
        "AF894FG": PlateStats(
            patente="AF894FG",
            visit_count=5,
            last_arrival=t1,
            last_exit=t2,
            has_active_stay=False,
        ),
        "AF894FH": PlateStats(
            patente="AF894FH",
            visit_count=2,
            last_arrival=t1,
            last_exit=None,
            has_active_stay=True,
        ),
    }


def test_get_next_sequence_wraps_and_defaults(monkeypatch):
    cursor = MagicMock()
    _mock_connect(monkeypatch, cursor)
    repo = DashboardRepository("Driver=ODBC;Server=localhost;")

    cursor.fetchone.return_value = None
    assert repo.get_next_sequence() == 0

    cursor.fetchone.return_value = (997,)
    assert repo.get_next_sequence() == 21

    cursor.fetchone.return_value = (0,)
    assert repo.get_next_sequence() == 24


def test_create_stay_validates_and_returns_id(monkeypatch):
    cursor = MagicMock()
    cursor.fetchone.return_value = (19,)
    connect = _mock_connect(monkeypatch, cursor)
    repo = DashboardRepository("Driver=ODBC;Server=localhost;")

    t_in = datetime(2026, 12, 22, 10, 0, 0)
    t_out = datetime(2026, 12, 22, 10, 30, 0)

    with pytest.raises(ValueError):
        repo.create_stay("", 0, t_in, t_out)
    with pytest.raises(ValueError):
        repo.create_stay("AB123CD", 1000, t_in, t_out)
    with pytest.raises(ValueError):
        repo.create_stay("AB123CD", 0, t_out, t_in)
    connect.assert_not_called()

    new_id = repo.create_stay(" ab123cd ", 48, t_in, t_out)
    assert new_id == 19
    sql, params = cursor.execute.call_args[0]
    assert "INSERT INTO [despachos_camiones]" in sql
    assert "SCOPE_IDENTITY()" in sql
    assert params == ("AB123CD", 48, t_in, t_out, 1)


def test_delete_stay(monkeypatch):
    cursor = MagicMock()
    _mock_connect(monkeypatch, cursor)
    repo = DashboardRepository("Driver=ODBC;Server=localhost;")

    cursor.rowcount = 1
    assert repo.delete_stay(7) is True
    sql, params = cursor.execute.call_args[0]
    assert "DELETE FROM [despachos_camiones]" in sql
    assert params == (7,)

    cursor.rowcount = 0
    assert repo.delete_stay(999) is False
