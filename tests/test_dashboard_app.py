"""Tests for the FastAPI Andon dashboard app and routes."""

from __future__ import annotations

import json
from datetime import datetime
from urllib.parse import parse_qs, urlparse

from fastapi.testclient import TestClient

from src.config import Settings
from src.dashboard.app import (
    create_app,
    format_duration_label,
    format_plate_display,
    format_time_since_label,
)
from src.dashboard.repository import DashboardStay, PlateStats, ThresholdConfig


class FakeDashboardRepo:
    def __init__(
        self,
        *,
        active_stay: DashboardStay | None = None,
        stays: list[DashboardStay] | None = None,
        thresholds: ThresholdConfig | None = None,
    ) -> None:
        self.active_stay = active_stay
        self.stays = list(stays or [])
        self.thresholds = thresholds or ThresholdConfig(30, 60)

    def get_active_stay(self) -> DashboardStay | None:
        return self.active_stay

    def get_stays_since(self, since: datetime) -> list[DashboardStay]:
        return [s for s in self.stays if s.hora_llegada >= since]

    def get_thresholds(self) -> ThresholdConfig:
        return self.thresholds

    def save_thresholds(self, yellow_minutes: int, red_minutes: int) -> None:
        if yellow_minutes <= 0:
            raise ValueError("El umbral amarillo debe ser mayor a 0 minutos.")
        if red_minutes <= yellow_minutes:
            raise ValueError("El umbral rojo debe ser mayor al umbral amarillo.")
        self.thresholds = ThresholdConfig(yellow_minutes, red_minutes)

    def list_recent_stays(self, limit: int = 20, offset: int = 0) -> list[DashboardStay]:
        ordered = sorted(
            self.stays,
            key=lambda s: (-s.hora_llegada.timestamp(), -s.id),
        )
        return ordered[offset : offset + limit]

    def count_stays(self) -> int:
        return len(self.stays)

    def get_plate_stats(self) -> dict[str, PlateStats]:
        grouped: dict[str, list[DashboardStay]] = {}
        for stay in self.stays:
            grouped.setdefault(stay.patente.upper(), []).append(stay)
        result: dict[str, PlateStats] = {}
        for plate, items in grouped.items():
            exits = [s.hora_salida for s in items if s.hora_salida is not None]
            result[plate] = PlateStats(
                patente=plate,
                visit_count=len(items),
                last_arrival=max(s.hora_llegada for s in items),
                last_exit=max(exits) if exits else None,
                has_active_stay=any(s.hora_salida is None for s in items),
            )
        return result

    def get_next_sequence(self) -> int:
        if not self.stays:
            return 0
        latest = max(self.stays, key=lambda s: (s.hora_llegada, s.id))
        return (latest.primer_secuencia + 24) % 1000

    def create_stay(
        self,
        patente: str,
        primer_secuencia: int,
        hora_llegada: datetime,
        hora_salida: datetime | None,
    ) -> int:
        cleaned_plate = patente.strip().upper()
        if not cleaned_plate or len(cleaned_plate) > 7:
            raise ValueError("La patente debe tener entre 1 y 7 caracteres.")
        if not (0 <= primer_secuencia <= 999):
            raise ValueError("La primer secuencia debe estar entre 0 y 999.")
        if hora_salida is not None and hora_salida < hora_llegada:
            raise ValueError("La hora de salida no puede ser anterior a la hora de llegada.")
        new_id = max((s.id for s in self.stays), default=0) + 1
        self.stays.append(
            DashboardStay(
                id=new_id,
                patente=cleaned_plate,
                primer_secuencia=primer_secuencia,
                hora_llegada=hora_llegada,
                hora_salida=hora_salida,
            )
        )
        return new_id

    def delete_stay(self, stay_id: int) -> bool:
        for idx, stay in enumerate(self.stays):
            if stay.id == stay_id:
                del self.stays[idx]
                return True
        return False

    def update_stay(
        self,
        stay_id: int,
        patente: str,
        primer_secuencia: int,
        hora_llegada: datetime,
        hora_salida: datetime | None,
    ) -> bool:
        cleaned_plate = patente.strip().upper()
        if not cleaned_plate or len(cleaned_plate) > 7:
            raise ValueError("La patente debe tener entre 1 y 7 caracteres.")
        if not (0 <= primer_secuencia <= 999):
            raise ValueError("La primer secuencia debe estar entre 0 y 999.")
        if hora_salida is not None and hora_salida < hora_llegada:
            raise ValueError("La hora de salida no puede ser anterior a la hora de llegada.")
        for idx, stay in enumerate(self.stays):
            if stay.id == stay_id:
                self.stays[idx] = DashboardStay(
                    id=stay.id,
                    patente=cleaned_plate,
                    primer_secuencia=primer_secuencia,
                    hora_llegada=hora_llegada,
                    hora_salida=hora_salida,
                )
                return True
        return False


def _make_settings(metadata_path: str) -> Settings:
    return Settings(
        _env_file=None,
        rtsp_url="rtsp://cam/stream",
        sql_connection_str="Driver=ODBC;Server=localhost;",
        model_metadata_path=metadata_path,
        dashboard_poll_seconds=7,
    )


def _write_metadata(tmp_path, classes: list[str]) -> str:
    path = tmp_path / "plate_classifier.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "architecture": "resnet18",
                "classes": ["NONE", *classes],
                "none_class": "NONE",
                "input_width": 640,
                "input_height": 180,
            }
        ),
        encoding="utf-8",
    )
    return str(path)


def test_format_helpers():
    assert format_duration_label(20) == "<1 min"
    assert format_duration_label(42 * 60) == "42 min"
    assert format_duration_label(68 * 60) == "1 h 08 min"
    assert format_plate_display("AF894FG") == "AF 894 FG"
    assert format_plate_display("KLM482") == "KLM 482"


def test_api_dashboard_idle_state(tmp_path):
    meta = _write_metadata(tmp_path, ["AF894FG", "AF894FH"])
    now = datetime(2026, 12, 22, 8, 56, 40)
    repo = FakeDashboardRepo(active_stay=None, stays=[])
    app = create_app(_make_settings(meta), repo=repo, now_fn=lambda: now)
    client = TestClient(app)

    resp = client.get("/api/dashboard")
    assert resp.status_code == 200
    data = resp.json()
    assert data["server_time"] == now.isoformat(timespec="seconds")
    assert data["status"] == "idle"
    assert data["active_stay"] is None
    assert data["stays"] == []
    assert data["chart_points"] == []
    assert data["thresholds"] == {"yellow_minutes": 30, "red_minutes": 60}
    assert "model_sync" not in data


def test_api_dashboard_active_stay_and_ordering(tmp_path):
    meta = _write_metadata(tmp_path, ["AF894FG", "AF894FH"])
    now = datetime(2026, 12, 22, 8, 56, 22)
    active = DashboardStay(
        id=2,
        patente="AF894FG",
        primer_secuencia=997,
        hora_llegada=datetime(2026, 12, 22, 8, 14, 22),
        hora_salida=None,
    )
    earlier = DashboardStay(
        id=1,
        patente="KLM482",
        primer_secuencia=973,
        hora_llegada=datetime(2026, 12, 22, 1, 15, 30),
        hora_salida=datetime(2026, 12, 22, 1, 49, 30),
    )
    too_old = DashboardStay(
        id=0,
        patente="AF894FH",
        hora_llegada=datetime(2026, 12, 21, 23, 55, 0),
        hora_salida=datetime(2026, 12, 22, 0, 15, 0),
    )
    repo = FakeDashboardRepo(active_stay=active, stays=[active, earlier, too_old])
    app = create_app(_make_settings(meta), repo=repo, now_fn=lambda: now)
    client = TestClient(app)

    data = client.get("/api/dashboard").json()
    assert data["status"] == "yellow"
    assert data["active_stay"]["patente"] == "AF894FG"
    assert data["active_stay"]["elapsed_seconds"] == 42 * 60
    assert data["active_stay"]["display_plate"] == "AF 894 FG"
    assert data["active_stay"]["plate_style"] == "mercosur"

    # Table stays: newest first (excludes too_old)
    assert [s["patente"] for s in data["stays"]] == ["AF894FG", "KLM482"]
    assert [s["primer_secuencia"] for s in data["stays"]] == [997, 973]
    assert data["stays"][0]["is_active"] is True
    assert data["stays"][1]["is_active"] is False
    assert data["stays"][1]["plate_style"] == "legacy"
    assert data["stays"][1]["display_plate"] == "KLM 482"

    # Chart points: oldest first
    assert [p["patente"] for p in data["chart_points"]] == ["KLM482", "AF894FG"]
    assert data["chart_points"][0]["is_active"] is False
    assert data["chart_points"][1]["is_active"] is True


def test_dashboard_html_renders(tmp_path):
    meta = _write_metadata(tmp_path, ["AF894FG", "AF894FH"])
    repo = FakeDashboardRepo()
    app = create_app(_make_settings(meta), repo=repo)
    client = TestClient(app)

    resp = client.get("/")
    assert resp.status_code == 200
    assert "TruckTime" in resp.text
    assert "Primer secuencia" in resp.text
    assert "chart.umd.min.js" in resp.text
    assert "Revisar patentes" not in resp.text


def test_config_html_lists_model_plates_with_stats(tmp_path):
    meta = _write_metadata(tmp_path, ["AF894FG", "AF894FK"])
    now = datetime(2026, 12, 22, 12, 0, 0)
    repo = FakeDashboardRepo(
        stays=[
            DashboardStay(
                id=1,
                patente="AF894FG",
                primer_secuencia=0,
                hora_llegada=datetime(2026, 12, 22, 10, 0, 0),
                hora_salida=datetime(2026, 12, 22, 10, 30, 0),
            ),
            DashboardStay(
                id=2,
                patente="AF894FG",
                primer_secuencia=24,
                hora_llegada=datetime(2026, 12, 22, 11, 0, 0),
                hora_salida=datetime(2026, 12, 22, 11, 18, 0),
            ),
            DashboardStay(
                id=3,
                patente="ZZ999ZZ",
                primer_secuencia=48,
                hora_llegada=datetime(2026, 12, 22, 11, 30, 0),
                hora_salida=None,
            ),
        ]
    )
    app = create_app(_make_settings(meta), repo=repo, now_fn=lambda: now)
    client = TestClient(app)

    resp = client.get("/config")
    assert resp.status_code == 200
    assert "Patentes válidas" not in resp.text
    assert '<h2 class="config-card-title">Patentes</h2>' in resp.text
    assert "3 registradas" in resp.text
    assert "AF 894 FG" in resp.text
    assert "AF 894 FK" in resp.text
    assert "ZZ 999 ZZ" in resp.text
    assert "No en modelo" in resp.text
    assert "Cantidad de visitas" in resp.text
    assert "Tiempo desde la última visita" in resp.text
    assert "42 min" in resp.text
    assert "En planta" in resp.text
    assert "Sin visitas" in resp.text
    assert "Sincronizada" not in resp.text
    assert "Sincronizado" not in resp.text
    assert "no coinciden con el modelo" not in resp.text
    assert "Estado en modelo" not in resp.text
    assert "dbo.patentes" not in resp.text
    assert "Agregar patente" not in resp.text


def test_format_time_since_label():
    now = datetime(2026, 12, 22, 12, 0, 0)
    assert format_time_since_label(None, now) == "Sin visitas"
    assert (
        format_time_since_label(
            PlateStats("AF894FG", 1, datetime(2026, 12, 22, 11, 30, 0), None, True),
            now,
        )
        == "En planta"
    )
    assert (
        format_time_since_label(
            PlateStats(
                "AF894FG",
                1,
                datetime(2026, 12, 22, 9, 0, 0),
                datetime(2026, 12, 22, 9, 45, 0),
                False,
            ),
            now,
        )
        == "2 h 15 min"
    )
    assert (
        format_time_since_label(
            PlateStats(
                "AF894FG",
                1,
                datetime(2026, 12, 20, 8, 0, 0),
                datetime(2026, 12, 20, 9, 0, 0),
                False,
            ),
            now,
        )
        == "2 d 3 h"
    )


def test_config_post_thresholds_valid_and_invalid(tmp_path):
    meta = _write_metadata(tmp_path, ["AF894FG", "AF894FH"])
    repo = FakeDashboardRepo()
    app = create_app(_make_settings(meta), repo=repo)
    client = TestClient(app)

    ok_resp = client.post(
        "/config/thresholds",
        data={"yellow_minutes": "20", "red_minutes": "45"},
        follow_redirects=False,
    )
    assert ok_resp.status_code == 303
    assert "ok" in parse_qs(urlparse(ok_resp.headers["location"]).query)
    assert repo.thresholds == ThresholdConfig(20, 45)

    bad_order = client.post(
        "/config/thresholds",
        data={"yellow_minutes": "45", "red_minutes": "20"},
        follow_redirects=False,
    )
    assert bad_order.status_code == 303
    assert "error" in parse_qs(urlparse(bad_order.headers["location"]).query)
    assert repo.thresholds == ThresholdConfig(20, 45)

    bad_type = client.post(
        "/config/thresholds",
        data={"yellow_minutes": "abc", "red_minutes": "60"},
        follow_redirects=False,
    )
    assert bad_type.status_code == 303
    assert "error" in parse_qs(urlparse(bad_type.headers["location"]).query)
    assert repo.thresholds == ThresholdConfig(20, 45)


def test_config_post_update_stay(tmp_path):
    meta = _write_metadata(tmp_path, ["AF894FG"])
    open_stay = DashboardStay(
        id=7,
        patente="AF894FG",
        primer_secuencia=24,
        hora_llegada=datetime(2026, 12, 22, 8, 0, 0),
        hora_salida=None,
    )
    repo = FakeDashboardRepo(stays=[open_stay])
    app = create_app(_make_settings(meta), repo=repo)
    client = TestClient(app)

    page = client.get("/config")
    assert page.status_code == 200
    assert "Corrección de estadías" in page.text
    assert "Primer secuencia" in page.text
    assert "Duración (min)" in page.text
    assert 'list="valid-plates-list"' in page.text
    assert 'value="24"' in page.text
    assert "2026-12-22T08:00:00" in page.text
    assert "Página 1 de 1" in page.text

    # Allows updating to any plate (not restricted to model plates)
    ok_resp = client.post(
        "/config/stays/7",
        data={
            "patente": "ab123cd",
            "primer_secuencia": "997",
            "hora_llegada": "2026-12-22T08:05:00",
            "hora_salida": "2026-12-22T08:40:00",
        },
        follow_redirects=False,
    )
    assert ok_resp.status_code == 303
    assert "ok" in parse_qs(urlparse(ok_resp.headers["location"]).query)
    assert repo.stays[0].patente == "AB123CD"
    assert repo.stays[0].primer_secuencia == 997
    assert repo.stays[0].hora_llegada == datetime(2026, 12, 22, 8, 5, 0)
    assert repo.stays[0].hora_salida == datetime(2026, 12, 22, 8, 40, 0)

    # Clear exit time to leave open again
    reopen_resp = client.post(
        "/config/stays/7",
        data={
            "patente": "AF894FG",
            "primer_secuencia": "0",
            "hora_llegada": "2026-12-22T08:05:00",
            "hora_salida": "",
        },
        follow_redirects=False,
    )
    assert reopen_resp.status_code == 303
    assert "ok" in parse_qs(urlparse(reopen_resp.headers["location"]).query)
    assert repo.stays[0].hora_salida is None
    assert repo.stays[0].primer_secuencia == 0

    # Reject out-of-range sequence
    bad_seq = client.post(
        "/config/stays/7",
        data={
            "patente": "AF894FG",
            "primer_secuencia": "1000",
            "hora_llegada": "2026-12-22T08:05:00",
            "hora_salida": "",
        },
        follow_redirects=False,
    )
    assert bad_seq.status_code == 303
    assert "error" in parse_qs(urlparse(bad_seq.headers["location"]).query)

    # Reject non-integer sequence
    bad_seq_type = client.post(
        "/config/stays/7",
        data={
            "patente": "AF894FG",
            "primer_secuencia": "abc",
            "hora_llegada": "2026-12-22T08:05:00",
            "hora_salida": "",
        },
        follow_redirects=False,
    )
    assert bad_seq_type.status_code == 303
    assert "error" in parse_qs(urlparse(bad_seq_type.headers["location"]).query)

    # Reject exit before arrival
    bad_order = client.post(
        "/config/stays/7",
        data={
            "patente": "AF894FG",
            "primer_secuencia": "0",
            "hora_llegada": "2026-12-22T09:00:00",
            "hora_salida": "2026-12-22T08:00:00",
        },
        follow_redirects=False,
    )
    assert bad_order.status_code == 303
    assert "error" in parse_qs(urlparse(bad_order.headers["location"]).query)

    # Reject missing stay ID
    missing_resp = client.post(
        "/config/stays/999",
        data={
            "patente": "AF894FG",
            "primer_secuencia": "0",
            "hora_llegada": "2026-12-22T08:00:00",
            "hora_salida": "",
        },
        follow_redirects=False,
    )
    assert missing_resp.status_code == 303
    assert "error" in parse_qs(urlparse(missing_resp.headers["location"]).query)


def test_config_post_create_and_delete_stay(tmp_path):
    meta = _write_metadata(tmp_path, ["AF894FG"])
    repo = FakeDashboardRepo(stays=[])
    app = create_app(_make_settings(meta), repo=repo)
    client = TestClient(app)

    page = client.get("/config")
    assert page.status_code == 200
    assert "Agregar estadía" in page.text
    assert 'id="create-stay-dialog"' in page.text
    assert 'id="delete-stay-dialog"' in page.text

    create_resp = client.post(
        "/config/stays",
        data={
            "patente": "zz111zz",
            "primer_secuencia": "997",
            "hora_llegada": "2026-12-22T08:00:00",
            "hora_salida": "2026-12-22T08:45:00",
        },
        follow_redirects=False,
    )
    assert create_resp.status_code == 303
    assert "ok" in parse_qs(urlparse(create_resp.headers["location"]).query)
    assert len(repo.stays) == 1
    assert repo.stays[0].patente == "ZZ111ZZ"
    assert repo.stays[0].primer_secuencia == 997
    created_id = repo.stays[0].id

    # Invalid create rejected
    bad_create = client.post(
        "/config/stays",
        data={
            "patente": "ZZ111ZZ",
            "primer_secuencia": "1001",
            "hora_llegada": "2026-12-22T08:00:00",
            "hora_salida": "",
        },
        follow_redirects=False,
    )
    assert bad_create.status_code == 303
    assert "error" in parse_qs(urlparse(bad_create.headers["location"]).query)
    assert len(repo.stays) == 1

    # Delete existing stay
    del_resp = client.post(f"/config/stays/{created_id}/delete", follow_redirects=False)
    assert del_resp.status_code == 303
    assert "ok" in parse_qs(urlparse(del_resp.headers["location"]).query)
    assert repo.stays == []

    # Delete missing stay
    missing_del = client.post("/config/stays/999/delete", follow_redirects=False)
    assert missing_del.status_code == 303
    assert "error" in parse_qs(urlparse(missing_del.headers["location"]).query)


def test_start_dashboard_server_stops_cleanly(monkeypatch, tmp_path):
    import threading
    import time

    import uvicorn

    from src.__main__ import start_dashboard_server

    started = threading.Event()
    stopped = threading.Event()

    def _fake_run(self):
        started.set()
        while not self.should_exit:
            time.sleep(0.01)
        stopped.set()

    monkeypatch.setattr(uvicorn.Server, "run", _fake_run)
    meta = _write_metadata(tmp_path, ["AF894FG"])
    settings = _make_settings(meta)

    server, thread = start_dashboard_server(settings)
    assert started.wait(timeout=2.0)
    assert server.config.host == "127.0.0.1"
    assert server.config.port == 11720
    assert thread.daemon is True

    server.should_exit = True
    thread.join(timeout=2.0)
    assert stopped.is_set()
    assert not thread.is_alive()
