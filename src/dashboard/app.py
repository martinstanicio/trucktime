"""FastAPI application factory and routes for the TruckTime Andon dashboard."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import quote

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.config import Settings
from src.dashboard.repository import (
    DashboardRepository,
    DashboardStay,
    PlateStats,
    ThresholdConfig,
    compute_wait_status,
    load_model_plates,
)

_PACKAGE_DIR = Path(__file__).resolve().parent
_TEMPLATES_DIR = _PACKAGE_DIR / "templates"
_STATIC_DIR = _PACKAGE_DIR / "static"

_MERCOSUR_RE = re.compile(r"^([A-Z]{2})([0-9]{3})([A-Z]{2})\Z")
_LEGACY_RE = re.compile(r"^([A-Z]{3})([0-9]{3})\Z")


class DashboardRepoProtocol(Protocol):
    """Minimal persistence contract required by the FastAPI app."""

    def get_active_stay(self) -> DashboardStay | None: ...

    def get_stays_since(self, since: datetime) -> list[DashboardStay]: ...

    def get_thresholds(self) -> ThresholdConfig: ...

    def save_thresholds(self, yellow_minutes: int, red_minutes: int) -> None: ...

    def list_recent_stays(self, limit: int = 20, offset: int = 0) -> list[DashboardStay]: ...

    def count_stays(self) -> int: ...

    def get_plate_stats(self) -> dict[str, PlateStats]: ...

    def get_next_sequence(self) -> int: ...

    def create_stay(
        self,
        patente: str,
        primer_secuencia: int,
        hora_llegada: datetime,
        hora_salida: datetime | None,
    ) -> int: ...

    def update_stay(
        self,
        stay_id: int,
        patente: str,
        primer_secuencia: int,
        hora_llegada: datetime,
        hora_salida: datetime | None,
    ) -> bool: ...

    def delete_stay(self, stay_id: int) -> bool: ...


def format_plate_display(plate: str) -> str:
    """Format Argentine plates for visual badges (`AF 894 FG`, `KLM 482`)."""
    cleaned = plate.strip().upper()
    m_mercosur = _MERCOSUR_RE.match(cleaned)
    if m_mercosur:
        return f"{m_mercosur.group(1)} {m_mercosur.group(2)} {m_mercosur.group(3)}"
    m_legacy = _LEGACY_RE.match(cleaned)
    if m_legacy:
        return f"{m_legacy.group(1)} {m_legacy.group(2)}"
    return cleaned


def plate_style(plate: str) -> Literal["mercosur", "legacy"]:
    """Return CSS badge style based on Argentine plate format."""
    cleaned = plate.strip().upper()
    if _LEGACY_RE.match(cleaned):
        return "legacy"
    return "mercosur"


def format_duration_label(total_seconds: float) -> str:
    """Format a stay duration in seconds into concise Spanish label (`42 min`, `1 h 08 min`)."""
    seconds = max(0, int(total_seconds))
    total_minutes = seconds // 60
    if total_minutes < 1:
        return "<1 min"
    if total_minutes < 60:
        return f"{total_minutes} min"
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours} h {minutes:02d} min"


def format_time_since_label(stats: PlateStats | None, now: datetime) -> str:
    """Format elapsed time since a plate's last visit."""
    if stats is None or stats.visit_count == 0:
        return "Sin visitas"
    if stats.has_active_stay:
        return "En planta"
    reference = stats.last_exit or stats.last_arrival
    if reference is None:
        return "Sin visitas"
    seconds = max(0, int((now - reference).total_seconds()))
    total_minutes = seconds // 60
    if total_minutes < 1:
        return "<1 min"
    if total_minutes < 60:
        return f"{total_minutes} min"
    total_hours, minutes = divmod(total_minutes, 60)
    if total_hours < 24:
        return f"{total_hours} h {minutes:02d} min"
    days, hours = divmod(total_hours, 24)
    return f"{days} d {hours} h"


def _config_redirect(*, ok: str | None = None, error: str | None = None) -> RedirectResponse:
    if ok is not None:
        return RedirectResponse(url=f"/config?ok={quote(ok)}", status_code=303)
    if error is not None:
        return RedirectResponse(url=f"/config?error={quote(error)}", status_code=303)
    return RedirectResponse(url="/config", status_code=303)


def _serialize_stay(
    stay: DashboardStay,
    now: datetime,
    thresholds: ThresholdConfig,
) -> dict[str, Any]:
    is_active = stay.hora_salida is None
    end_time = now if is_active else stay.hora_salida
    assert end_time is not None
    duration_seconds = max(0, int((end_time - stay.hora_llegada).total_seconds()))
    status = compute_wait_status(duration_seconds, thresholds)
    return {
        "id": stay.id,
        "patente": stay.patente,
        "primer_secuencia": stay.primer_secuencia,
        "display_plate": format_plate_display(stay.patente),
        "plate_style": plate_style(stay.patente),
        "hora_llegada": stay.hora_llegada.isoformat(timespec="seconds"),
        "llegada_time": stay.hora_llegada.strftime("%H:%M:%S"),
        "llegada_short": stay.hora_llegada.strftime("%H:%M"),
        "hora_salida": stay.hora_salida.isoformat(timespec="seconds") if stay.hora_salida else None,
        "salida_time": stay.hora_salida.strftime("%H:%M:%S") if stay.hora_salida else None,
        "is_active": is_active,
        "duration_seconds": duration_seconds,
        "duration_minutes": round(duration_seconds / 60.0, 1),
        "duration_label": format_duration_label(duration_seconds),
        "status": status,
    }


def build_dashboard_payload(
    repo: DashboardRepoProtocol,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Assemble the full JSON snapshot consumed by `/` and `/api/dashboard`."""
    current = now if now is not None else datetime.now()
    since = current - timedelta(hours=8)

    thresholds = repo.get_thresholds()
    active_stay_row = repo.get_active_stay()
    stays_rows = repo.get_stays_since(since)

    active_stay: dict[str, Any] | None = None
    active_elapsed: int | None = None
    if active_stay_row is not None:
        active_elapsed = max(0, int((current - active_stay_row.hora_llegada).total_seconds()))
        active_stay = {
            "id": active_stay_row.id,
            "patente": active_stay_row.patente,
            "display_plate": format_plate_display(active_stay_row.patente),
            "plate_style": plate_style(active_stay_row.patente),
            "hora_llegada": active_stay_row.hora_llegada.isoformat(timespec="seconds"),
            "llegada_time": active_stay_row.hora_llegada.strftime("%H:%M:%S"),
            "elapsed_seconds": active_elapsed,
        }

    overall_status = compute_wait_status(active_elapsed, thresholds)
    serialized_stays = [_serialize_stay(stay, current, thresholds) for stay in stays_rows]
    chart_points = sorted(serialized_stays, key=lambda item: (item["hora_llegada"], item["id"]))

    return {
        "server_time": current.isoformat(timespec="seconds"),
        "server_date_label": current.strftime("%d/%m/%Y"),
        "server_time_label": current.strftime("%H:%M:%S"),
        "status": overall_status,
        "thresholds": asdict(thresholds),
        "active_stay": active_stay,
        "stays": serialized_stays,
        "chart_points": chart_points,
    }


def create_app(
    settings: Settings,
    repo: DashboardRepoProtocol | None = None,
    now_fn: Callable[[], datetime] = datetime.now,
) -> FastAPI:
    """Create and configure the FastAPI Andon dashboard application."""
    repository: DashboardRepoProtocol = (
        repo
        if repo is not None
        else DashboardRepository(
            connection_str=settings.sql_connection_str,
            dispatch_table=settings.dispatch_table_name,
            config_table=settings.config_table_name,
        )
    )

    app = FastAPI(title="TruckTime Andon", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    def format_datetime_local(value: datetime | None) -> str:
        if value is None:
            return ""
        return value.strftime("%Y-%m-%dT%H:%M:%S")

    def format_duration_minutes(stay: DashboardStay) -> str:
        if stay.hora_salida is None:
            return ""
        total_seconds = max(0.0, (stay.hora_salida - stay.hora_llegada).total_seconds())
        return str(round(total_seconds / 60.0))

    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    templates.env.filters["format_plate"] = format_plate_display
    templates.env.filters["plate_style"] = plate_style
    templates.env.filters["dt_local"] = format_datetime_local
    templates.env.filters["duration_minutes"] = format_duration_minutes

    @app.get("/", response_class=HTMLResponse)
    def dashboard_page(request: Request) -> HTMLResponse:
        payload = build_dashboard_payload(repository, now=now_fn())
        return templates.TemplateResponse(
            request=request,
            name="dashboard.html",
            context={
                "payload": payload,
                "poll_seconds": settings.dashboard_poll_seconds,
            },
        )

    @app.get("/api/dashboard", response_class=JSONResponse)
    def dashboard_api() -> JSONResponse:
        payload = build_dashboard_payload(repository, now=now_fn())
        return JSONResponse(content=payload)

    @app.get("/config", response_class=HTMLResponse)
    def config_page(
        request: Request,
        ok: str | None = None,
        error: str | None = None,
        page: int = 1,
    ) -> HTMLResponse:
        page_size = 20
        total_stays = repository.count_stays()
        total_pages = max(1, (total_stays + page_size - 1) // page_size)
        current_page = min(max(1, page), total_pages)
        offset = (current_page - 1) * page_size

        current = now_fn()
        plates = load_model_plates(settings.model_metadata_path)
        model_plates_set = set(plates)
        stats_by_plate = repository.get_plate_stats()
        all_plates = sorted(model_plates_set | set(stats_by_plate.keys()))
        plate_rows = [
            {
                "patente": plate,
                "in_model": plate in model_plates_set,
                "visit_count": stats_by_plate[plate].visit_count
                if plate in stats_by_plate
                else 0,
                "time_since_last_visit": format_time_since_label(
                    stats_by_plate.get(plate), current
                ),
            }
            for plate in all_plates
        ]
        thresholds = repository.get_thresholds()
        recent_stays = repository.list_recent_stays(limit=page_size, offset=offset)
        next_sequence = repository.get_next_sequence()
        return templates.TemplateResponse(
            request=request,
            name="config.html",
            context={
                "plates": plates,
                "plate_rows": plate_rows,
                "thresholds": thresholds,
                "recent_stays": recent_stays,
                "next_sequence": next_sequence,
                "default_arrival": current,
                "page": current_page,
                "total_pages": total_pages,
                "total_stays": total_stays,
                "ok": ok,
                "error": error,
            },
        )

    @app.post("/config/thresholds")
    def update_thresholds(
        yellow_minutes: str = Form(...),
        red_minutes: str = Form(...),
    ) -> RedirectResponse:
        try:
            yellow_val = int(yellow_minutes)
            red_val = int(red_minutes)
        except ValueError:
            return _config_redirect(error="Los umbrales deben ser números enteros en minutos.")
        try:
            repository.save_thresholds(yellow_val, red_val)
        except ValueError as exc:
            return _config_redirect(error=str(exc))
        return _config_redirect(ok="Umbrales actualizados correctamente.")

    @app.post("/config/stays")
    def create_stay_route(
        patente: str = Form(...),
        primer_secuencia: str = Form(...),
        hora_llegada: str = Form(...),
        hora_salida: str = Form(default=""),
    ) -> RedirectResponse:
        cleaned_plate = patente.strip().upper()
        try:
            seq_val = int(primer_secuencia.strip())
        except ValueError:
            return _config_redirect(
                error="La primer secuencia debe ser un número entero entre 0 y 999."
            )
        raw_arrival = hora_llegada.strip()
        raw_exit = hora_salida.strip()
        try:
            arrival = datetime.fromisoformat(raw_arrival)
            exit_time = datetime.fromisoformat(raw_exit) if raw_exit else None
        except ValueError:
            return _config_redirect(error="Formato de fecha/hora inválido.")
        try:
            new_id = repository.create_stay(
                cleaned_plate,
                seq_val,
                arrival,
                exit_time,
            )
        except ValueError as exc:
            return _config_redirect(error=str(exc))
        return _config_redirect(ok=f"Estadía #{new_id} agregada correctamente.")

    @app.post("/config/stays/{stay_id}")
    def update_stay_route(
        stay_id: int,
        patente: str = Form(...),
        primer_secuencia: str = Form(...),
        hora_llegada: str = Form(...),
        hora_salida: str = Form(default=""),
    ) -> RedirectResponse:
        cleaned_plate = patente.strip().upper()
        try:
            seq_val = int(primer_secuencia.strip())
        except ValueError:
            return _config_redirect(
                error="La primer secuencia debe ser un número entero entre 0 y 999."
            )
        raw_arrival = hora_llegada.strip()
        raw_exit = hora_salida.strip()
        try:
            arrival = datetime.fromisoformat(raw_arrival)
            exit_time = datetime.fromisoformat(raw_exit) if raw_exit else None
        except ValueError:
            return _config_redirect(error="Formato de fecha/hora inválido.")
        try:
            updated = repository.update_stay(
                stay_id,
                cleaned_plate,
                seq_val,
                arrival,
                exit_time,
            )
        except ValueError as exc:
            return _config_redirect(error=str(exc))
        if not updated:
            return _config_redirect(error=f"No se encontró la estadía #{stay_id}.")
        return _config_redirect(ok=f"Estadía #{stay_id} actualizada correctamente.")

    @app.post("/config/stays/{stay_id}/delete")
    def delete_stay_route(stay_id: int) -> RedirectResponse:
        deleted = repository.delete_stay(stay_id)
        if not deleted:
            return _config_redirect(error=f"No se encontró la estadía #{stay_id}.")
        return _config_redirect(ok=f"Estadía #{stay_id} eliminada correctamente.")

    return app
