# TruckTime Andon Dashboard & Config — Design

**Date:** 2026-12-21
**Status:** Approved

## Intent & Why

TruckTime already monitors the dispatch bay RTSP camera and logs truck arrival/departure stays in SQL Server (`dbo.despachos_camiones`). Dispatch staff need a **fixed, glanceable andon display** on a monitor with no keyboard or mouse attached so they can immediately see which truck is currently in the bay, how long it has been waiting, and how recent stays over the last 24 hours compare. Administrators occasionally access a **configuration page** remotely to maintain valid license plates and adjust waiting-time thresholds without editing SQL manually.

## Goals

- Keep the implementation **as simple as possible**: a **100% Python** web app (`FastAPI` + `Jinja2` + local `Chart.js`) with zero Node/npm build step and offline-capable static assets.
- Run **both** the periodic LPR scan loop and the dashboard from a **single command**: `uv run trucktime` (default port **`11702`**).
- **Andon dashboard (`/`)**:
  - Show the currently present truck (latest row where `hora_salida IS NULL`, ignoring `confirmacion`): plate, arrival time, live elapsed waiting time (ticking client-side every second), and color state (green default, yellow after yellow threshold, red after red threshold).
  - Show a calm idle state when no truck is currently present (`hora_salida IS NULL` returns no rows).
  - Show a **line chart** of waiting duration per truck stay over the last 24 hours (`hora_llegada >= now - 24h`, chronological order).
  - Show a **table** of stays over the last 24 hours with columns: `patente`, `hora_llegada`, `hora_salida` (showing "En planta" when `NULL`), and `duración`.
  - Refresh automatically via lightweight HTTP polling without WebSockets or full-page reloads.
- **Configuration page (`/config`)**:
  - Add and remove valid plates in `dbo.patentes` (uppercase, max 7 chars, exact match).
  - Update waiting-time thresholds (yellow and red, in minutes; green is the default below yellow) persisted in a new SQL Server table `dbo.TruckTime`.
  - Display a clear **warning banner** whenever `dbo.patentes` does not match the trained model's plate classes from `MODEL_METADATA_PATH` (`classes` minus `none_class`), listing both `missing_in_model` and `extra_in_model`.
  - Reuse `load_metadata()` from `src/model_io.py` and the existing `Settings` class in `src/config.py`.

## Non-Goals

- No separate CLI command, separate process manager, or optional dependency extra for the dashboard.
- No authentication/login system (trusted internal dispatch network / localhost kiosk).
- No camera live video stream in the dashboard.
- No model retraining trigger from the UI (only the mismatch warning is displayed).
- No use of the `confirmacion` column in dashboard queries, charts, or UI states (strictly internal to the LPR service).
- No WebSockets or SPA frontend frameworks (React/Vue/etc.).

## Anti-Goals

- Flickering, full-page reloads, or browser chrome clutter on the 24/7 kiosk monitor.
- Sharing a single non-thread-safe `pyodbc.Connection` between the LPR scan thread and FastAPI request threads.
- External CDN dependencies (Chart.js must be vendored locally so the dashboard works offline).
- Unnecessary abstractions or extra operational complexity.

## Constraints

- **Platform:** Windows Server / Windows 10/11 in production, Python 3.11–3.12 managed with `uv`.
- **Database:** Microsoft SQL Server 2023 via `pyodbc` and ODBC Driver 18.
- **Timestamps:** `src/service.py` records naive local timestamps via `datetime.now()` into `DATETIME2(0)`. Dashboard queries and client-side timers must stay consistent with naive server-local time.
- **Existing schema:** `dbo.despachos_camiones (ID, patente, hora_llegada, hora_salida, confirmacion)` and `dbo.patentes (patente)`.
- **New table:** `dbo.TruckTime` for configuration (thresholds).
- **Existing entrypoint:** `src/__main__.py` runs `TruckTimeService.run_forever(stop_event)` and handles `SIGINT`/`SIGTERM`/`SIGBREAK` cleanly on Windows.

## Approaches Considered

1. **FastAPI + Jinja2 + Chart.js local *(Selected)***
   - *Trade-offs:* Tiny footprint, rock-solid 24/7 polling recovery, complete control over high-contrast andon layout, offline-ready vendored `chart.js`, zero Node/build step. Requires writing HTML/CSS templates and ~50 lines of vanilla JS.
2. **NiceGUI**
   - *Trade-offs:* Pure Python UI without HTML/JS, built-in charts/tables. Heavier dependency and relies on persistent WebSockets, less direct CSS control for a stark industrial andon screen.
3. **Streamlit**
   - *Trade-offs:* Fastest to prototype in pure Python. Poor fit for a 24/7 kiosk display because full-script reruns cause flicker, higher CPU/RAM usage on auto-refresh, and report-app chrome.

**Why FastAPI + Jinja2 + Chart.js was picked:** Best stability for an unattended 24/7 fixed monitor, minimal dependencies, and total visual control while staying 100% Python.

## Decisions Made

### Decided by the user
- Stack: **FastAPI + Jinja2 + Chart.js local**.
- Ignore the `confirmacion` column completely in the dashboard.
- Use a new SQL Server table named **`dbo.TruckTime`** for configuration.
- Show a warning in the UI when valid plates in `dbo.patentes` diverge from the classes in `plate_classifier.json`.
- Target UX: fixed dispatch monitor with no keyboard/mouse attached; rare configuration updates done via remote access.
- **Single command:** `uv run trucktime` runs both the periodic LPR scan loop and the web dashboard. Keep it as simple as possible.
- **Default port:** `11702`.

### Proposed calls (to confirm with user)
- **In-process startup (`src/__main__.py`):**
  - Start `uvicorn.Server` in a background daemon thread with signal handler installation disabled (`install_signal_handlers` overridden to a no-op) so the main thread keeps handling `SIGINT`/`SIGTERM`/`SIGBREAK`.
  - When `stop_event` fires, set `server.should_exit = True` and join the dashboard thread briefly during shutdown.
  - Add `fastapi`, `uvicorn`, `jinja2`, and `python-multipart` directly to `[project].dependencies` in `pyproject.toml`.
- **Configuration (`src/config.py`):**
  - Reuse the existing `Settings` class, adding:
    - `dashboard_host: str = "127.0.0.1"` (override with `DASHBOARD_HOST=0.0.0.0` in `.env` for LAN access)
    - `dashboard_port: int = 11702` (`DASHBOARD_PORT`)
    - `dashboard_poll_seconds: int = 10` (`DASHBOARD_POLL_SECONDS`)
    - `config_table_name: str = "TruckTime"` (`CONFIG_TABLE_NAME`)
- **`dbo.TruckTime` schema (`sql/init.sql`):**
  ```sql
  CREATE TABLE dbo.TruckTime (
      id TINYINT NOT NULL PRIMARY KEY CHECK (id = 1),
      yellow_threshold_minutes INT NOT NULL CHECK (yellow_threshold_minutes > 0),
      red_threshold_minutes INT NOT NULL CHECK (red_threshold_minutes > yellow_threshold_minutes)
  );
  ```
  Seeded idempotently with defaults (`yellow = 30`, `red = 60` minutes). If the table exists with 0 rows at runtime, fall back to `30`/`60` min and log a warning; saving from `/config` uses an upsert on `id = 1`.
- **Thread-safe DB access (`src/dashboard/repository.py`):**
  - Keep `SqlServerRepository` untouched for the scan loop thread.
  - `DashboardRepository` opens a short-lived `pyodbc` connection per request (reusing `_validate_table_name` from `src/repository.py` and ODBC pooling), so the scan loop and web server never contend on one connection.
- **Dashboard rules:**
  - Active truck = latest row from `dbo.despachos_camiones` where `hora_salida IS NULL` ordered by `hora_llegada DESC, ID DESC`.
  - Status color: green if `elapsed < yellow`, yellow if `yellow <= elapsed < red`, red if `elapsed >= red`.
  - Last 24h window: `hora_llegada >= now - 24h` using server `datetime.now()`. For an ongoing stay (`hora_salida IS NULL`), duration is computed up to `now`.
  - Table order: newest first (`ORDER BY hora_llegada DESC, ID DESC`). Chart order: chronological (`ORDER BY hora_llegada ASC, ID ASC`).
  - `/api/dashboard` returns `server_time` ISO string and `elapsed_seconds` for the active stay so the client-side 1s timer stays synced.
- **Model mismatch check:**
  - Reuses `load_metadata()` from `src/model_io.py` comparing `dbo.patentes` against `set(metadata.classes) - {metadata.none_class}`.
  - If `MODEL_METADATA_PATH` is missing, unreadable, or invalid JSON, neither `/` nor `/config` crashes; both render normally with a `"metadata del modelo no disponible"` warning state.
- **Plate validation on `/config`:**
  - Strip whitespace, uppercase, require 1–7 alphanumeric characters (matching `VARCHAR(7)`), reject duplicates with an inline error.
  - Deleting a plate removes it only from `dbo.patentes`; historical stays remain intact.
- **Static assets:**
  - Vendor `chart.umd.min.js` directly in `src/dashboard/static/` (no CDN calls).

## Architecture Overview

```
sql/init.sql                  # Adds dbo.TruckTime table + default row (id=1, 30m/60m)
pyproject.toml                # Adds fastapi, uvicorn, jinja2, python-multipart to dependencies
.env.example                  # Documents DASHBOARD_HOST, DASHBOARD_PORT=11702, DASHBOARD_POLL_SECONDS, CONFIG_TABLE_NAME
src/config.py                 # Adds optional dashboard fields to existing Settings
src/__main__.py               # Starts uvicorn server in background thread alongside service.run_forever()
src/dashboard/
  __init__.py
  app.py                      # FastAPI app factory & routes (/, /config, /api/dashboard, /config/*)
  repository.py               # Short-lived pyodbc queries for stays, plates, and dbo.TruckTime
  templates/
    dashboard.html            # Full-screen andon view (hero card + Chart.js line + 24h table)
    config.html               # Plates CRUD + yellow/red thresholds + model mismatch banner
  static/
    style.css                 # High-contrast industrial andon styling
    dashboard.js              # Polling (/api/dashboard), 1s live timer, Chart.js rendering
    chart.umd.min.js          # Vendored Chart.js (offline)
tests/
  test_dashboard_repository.py
  test_dashboard_app.py
```

## Left to the Builder

- Exact visual styling tokens (font stack, spacing, responsive breakpoints for 1080p/4K TVs).
- Exact error/success flash messaging layout on `/config`.
- Choice of Chart.js v4 UMD build to vendor.
