# TruckTime Andon Dashboard & Config Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a lightweight, offline-capable 100% Python Andon dashboard (`/`) and configuration page (`/config`) to TruckTime, running inside the single `uv run trucktime` command on default port `11702`.

**Architecture:** `src/__main__.py` starts a `uvicorn.Server` running a FastAPI app (`src/dashboard/app.py`) in a background daemon thread alongside the existing `TruckTimeService.run_forever(stop_event)` scan loop. `src/dashboard/repository.py` opens short-lived `pyodbc` connections per request so the web server never shares `SqlServerRepository._conn` with the scan thread. The frontend uses Jinja2 templates, dark industrial CSS, vanilla JS polling (`/api/dashboard`), and a locally vendored `chart.umd.min.js`.

**Tech Stack:** Python 3.11–3.12 (`uv`), FastAPI, Uvicorn, Jinja2, `python-multipart`, `pyodbc` (SQL Server 2023), Chart.js v4 (vendored UMD), pytest / `fastapi.testclient`, Ruff, `ty`.

**Spec:** [2026-12-21-andon-dashboard-design.md](../specs/2026-12-21-andon-dashboard-design.md)

## Global Constraints

- Single command: `uv run trucktime` starts both the LPR scan loop and the dashboard (no separate CLI script or optional dependency extra).
- Default bind host `127.0.0.1`, default port `11702`, default polling `10` seconds, default config table `TruckTime`.
- Ignore `confirmacion` completely in all dashboard SQL queries, API payloads, charts, and UI states.
- Use naive server-local `datetime.now()` for active elapsed calculations and the 24-hour window (`hora_llegada >= now - 24h`), matching `src/service.py`.
- Never share a single `pyodbc.Connection` between the LPR scan thread and FastAPI request threads.
- Zero Node.js/npm dependencies and zero external CDN links (`chart.umd.min.js` must be vendored locally).
- Reuse `load_metadata()` from `src/model_io.py` and `_validate_table_name()` from `src/repository.py`.
- Spanish (Argentina) UI copy.

## Review Focus

- `dbo.TruckTime` exists with 0 rows in an already-initialized database: `get_thresholds()` must return `ThresholdConfig(30, 60)` without crashing, and `save_thresholds()` must upsert row `id = 1`.
- `MODEL_METADATA_PATH` is missing, unreadable, or invalid JSON: `/` and `/config` must still render normally with `model_sync.status == "unavailable"` instead of returning HTTP 500.
- Plate input on `/config` has leading/trailing whitespace, lowercase letters, >7 chars, non-alphanumeric symbols, or duplicates an existing plate: must normalize valid input and reject invalid/duplicate input with a clear redirect error message.
- Threshold update submits non-numeric values, `yellow <= 0`, or `red <= yellow`: must reject without modifying the DB and redirect with an inline error message.
- Active stay crosses from green → yellow → red while open: both `/api/dashboard` and the client-side 1-second timer must compute status using `elapsed < yellow`, `yellow <= elapsed < red`, `elapsed >= red` against the server's `server_time`.

---

## File Structure

- Modify: `sql/init.sql` — add `dbo.TruckTime` table + idempotent default row (`id = 1`, `yellow = 30`, `red = 60`).
- Modify: `pyproject.toml` — add `fastapi`, `uvicorn`, `jinja2`, `python-multipart` to `[project].dependencies` and `httpx` to `[dependency-groups].dev`.
- Modify: `.env.example` — document `DASHBOARD_HOST`, `DASHBOARD_PORT=11702`, `DASHBOARD_POLL_SECONDS`, `CONFIG_TABLE_NAME`.
- Modify: `src/config.py` — add dashboard fields to `Settings`.
- Modify: `src/__main__.py` — run `uvicorn.Server` in a background thread alongside `service.run_forever(stop_event)`.
- Modify: `README.md` — briefly note the dashboard URL (`http://127.0.0.1:11702`) and new env vars.
- Create: `src/dashboard/__init__.py`
- Create: `src/dashboard/repository.py` — `ThresholdConfig`, `DashboardStay`, `ModelSyncStatus`, `DuplicatePlateError`, `DashboardRepository`, `check_model_plate_sync`, `normalize_plate`, `compute_wait_status`.
- Create: `src/dashboard/app.py` — `create_app()` factory and all HTML/JSON routes.
- Create: `src/dashboard/static/chart.umd.min.js` — vendored Chart.js v4 UMD build.
- Create: `src/dashboard/static/style.css` — dark industrial Andon stylesheet.
- Create: `src/dashboard/static/dashboard.js` — polling loop, 1s live timer, progress bar, Chart.js rendering, table update.
- Create: `src/dashboard/templates/dashboard.html` — main Andon view (`/`).
- Create: `src/dashboard/templates/config.html` — configuration view (`/config`).
- Modify: `tests/test_config.py` — cover new dashboard settings and validation bounds.
- Create: `tests/test_dashboard_repository.py` — unit tests for repository queries, upsert, plate validation, and model sync check.
- Create: `tests/test_dashboard_app.py` — `TestClient` tests for `/`, `/api/dashboard`, `/config`, forms, error paths, and shutdown helper.

---

### Task 1: SQL schema, dependencies & dashboard settings

**Files:**
- Modify: `sql/init.sql`
- Modify: `pyproject.toml`
- Modify: `.env.example`
- Modify: `src/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces on `src.config.Settings`:
  - `dashboard_host: str = "127.0.0.1"`
  - `dashboard_port: int = 11702` (`1 <= port <= 65535`)
  - `dashboard_poll_seconds: int = 10` (`> 0`)
  - `config_table_name: str = "TruckTime"` (`min_length=1`)

- [ ] **Step 1: Write failing tests in `tests/test_config.py`**

Add assertions for the new defaults in `test_settings_defaults`, overrides in `test_settings_override_from_env`, and invalid bounds in `test_settings_validation_rejects_invalid_bounds`:

```python
# In test_settings_defaults:
assert s.dashboard_host == "127.0.0.1"
assert s.dashboard_port == 11702
assert s.dashboard_poll_seconds == 10
assert s.config_table_name == "TruckTime"

# In test_settings_override_from_env:
monkeypatch.setenv("DASHBOARD_HOST", "0.0.0.0")
monkeypatch.setenv("DASHBOARD_PORT", "8080")
monkeypatch.setenv("DASHBOARD_POLL_SECONDS", "5")
monkeypatch.setenv("CONFIG_TABLE_NAME", "TruckTimeCfg")
assert s.dashboard_host == "0.0.0.0"
assert s.dashboard_port == 8080
assert s.dashboard_poll_seconds == 5
assert s.config_table_name == "TruckTimeCfg"

# In test_settings_validation_rejects_invalid_bounds parametrize:
(("DASHBOARD_PORT", "0"),)
(("DASHBOARD_PORT", "70000"),)
(("DASHBOARD_POLL_SECONDS", "0"),)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_config.py -v`
Expected: FAIL with `AttributeError: 'Settings' object has no attribute 'dashboard_host'` (or similar).

- [ ] **Step 3: Update `src/config.py`, `sql/init.sql`, `pyproject.toml`, and `.env.example`**

- In `src/config.py`, add the four fields on `Settings` with the bounds specified in **Interfaces**.
- In `sql/init.sql`, add idempotent `CREATE TABLE dbo.TruckTime` (`id TINYINT NOT NULL PRIMARY KEY CHECK (id = 1)`, `yellow_threshold_minutes INT NOT NULL CHECK (yellow_threshold_minutes > 0)`, `red_threshold_minutes INT NOT NULL CHECK (red_threshold_minutes > yellow_threshold_minutes)`) and idempotent `IF NOT EXISTS (SELECT 1 FROM dbo.TruckTime WHERE id = 1) INSERT INTO dbo.TruckTime (id, yellow_threshold_minutes, red_threshold_minutes) VALUES (1, 30, 60);`.
- In `pyproject.toml`, add `"fastapi"`, `"uvicorn"`, `"jinja2"`, `"python-multipart"` to `[project].dependencies`, and `"httpx"` to `[dependency-groups].dev`.
- In `.env.example`, add commented/default entries for `DASHBOARD_HOST=127.0.0.1`, `DASHBOARD_PORT=11702`, `DASHBOARD_POLL_SECONDS=10`, `CONFIG_TABLE_NAME=TruckTime`.

- [ ] **Step 4: Sync dependencies and run config tests**

Run: `uv sync && python -m pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add sql/init.sql pyproject.toml uv.lock .env.example src/config.py tests/test_config.py
git commit -m "feat: add TruckTime config table, dashboard deps, and settings"
```

---

### Task 2: Thread-safe `DashboardRepository` & model sync helper

**Files:**
- Create: `src/dashboard/__init__.py`
- Create: `src/dashboard/repository.py`
- Test: `tests/test_dashboard_repository.py`

**Interfaces:**
- Consumes: `_validate_table_name` from `src/repository.py`; `load_metadata` from `src/model_io.py`.
- Produces in `src/dashboard/repository.py`:
  - `DEFAULT_YELLOW_MINUTES = 30`, `DEFAULT_RED_MINUTES = 60`
  - `class DuplicatePlateError(ValueError)`
  - `@dataclass(frozen=True) class ThresholdConfig(yellow_minutes: int, red_minutes: int)`
  - `@dataclass(frozen=True) class DashboardStay(id: int, patente: str, hora_llegada: datetime, hora_salida: datetime | None)`
  - `@dataclass(frozen=True) class ModelSyncStatus(status: Literal["ok", "mismatch", "unavailable"], missing_in_model: list[str], extra_in_model: list[str], error: str | None = None)`
  - `def normalize_plate(raw: str) -> str` — strips whitespace, uppercases, requires `^[A-Z0-9]{1,7}$`, otherwise raises `ValueError`.
  - `def compute_wait_status(elapsed_seconds: float | None, thresholds: ThresholdConfig) -> Literal["idle", "green", "yellow", "red"]`
  - `def check_model_plate_sync(valid_plates: Iterable[str], metadata_path: str | Path) -> ModelSyncStatus`
  - `class DashboardRepository`:
    - `__init__(self, connection_str: str, dispatch_table: str = "despachos_camiones", plates_table: str = "patentes", config_table: str = "TruckTime")`
    - `get_active_stay(self) -> DashboardStay | None`
    - `get_stays_since(self, since: datetime) -> list[DashboardStay]`
    - `get_thresholds(self) -> ThresholdConfig`
    - `save_thresholds(self, yellow_minutes: int, red_minutes: int) -> None`
    - `list_plates(self) -> list[str]`
    - `add_plate(self, plate: str) -> str`
    - `delete_plate(self, plate: str) -> bool`

- [ ] **Step 1: Write failing tests in `tests/test_dashboard_repository.py`**

Cover:
- `test_normalize_plate_accepts_and_normalizes`: `" af894fg "` → `"AF894FG"`.
- `test_normalize_plate_rejects_invalid`: `""`, `"   "`, `"AF894FG1"`, `"AF-894F"` all raise `ValueError`.
- `test_compute_wait_status_boundaries`: `None` → `"idle"`, `1799` → `"green"`, `1800` → `"yellow"`, `3599` → `"yellow"`, `3600` → `"red"` (with 30/60 min thresholds).
- `test_check_model_plate_sync_ok`: DB plates equal model classes minus `NONE` → `status == "ok"`, empty lists.
- `test_check_model_plate_sync_mismatch`: detects both `missing_in_model` and `extra_in_model`, sorted.
- `test_check_model_plate_sync_unavailable_when_missing_or_invalid_json`: missing file and corrupt JSON both return `status == "unavailable"` with non-empty `error` without raising.
- `test_get_thresholds_falls_back_when_empty`: mocked cursor returning `None` returns `ThresholdConfig(30, 60)`.
- `test_save_thresholds_validates_bounds`: rejects `yellow <= 0` and `red <= yellow` with `ValueError` before touching DB; executes upsert SQL on `id = 1` for valid values.
- `test_get_active_stay_ignores_confirmacion_column`: verifies SQL selects `WHERE hora_salida IS NULL` without filtering on `confirmacion`.
- `test_get_stays_since_ignores_confirmacion_column`: verifies SQL filters on `hora_llegada >= ?` ordered `DESC` without filtering on `confirmacion`.
- `test_add_plate_raises_duplicate_on_integrity_error`: mocked `pyodbc.IntegrityError` raises `DuplicatePlateError`.
- `test_delete_plate_returns_bool`: `rowcount == 1` → `True`, `rowcount == 0` → `False`.
- `test_rejects_invalid_table_name`: invalid SQL identifier raises `ValueError`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_dashboard_repository.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.dashboard'`.

- [ ] **Step 3: Implement `src/dashboard/__init__.py` and `src/dashboard/repository.py`**

Implement the exact dataclasses, helpers, and `DashboardRepository` using short-lived `pyodbc.connect(self._connection_str, autocommit=False)` context managers (commit on write, rollback on error, always close cursor and connection). `save_thresholds` uses `MERGE` on `id = 1`. `get_thresholds` catches empty result (`row is None`), logs a warning via `structlog`, and returns `ThresholdConfig(DEFAULT_YELLOW_MINUTES, DEFAULT_RED_MINUTES)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_dashboard_repository.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/dashboard/__init__.py src/dashboard/repository.py tests/test_dashboard_repository.py
git commit -m "feat: add thread-safe DashboardRepository and model sync helper"
```

---

### Task 3: FastAPI application & routes

**Files:**
- Create: `src/dashboard/app.py`
- Test: `tests/test_dashboard_app.py`

**Interfaces:**
- Consumes: `Settings` from `src/config.py`; `DashboardRepository`, `DashboardStay`, `DuplicatePlateError`, `ModelSyncStatus`, `ThresholdConfig`, `check_model_plate_sync`, `compute_wait_status` from `src/dashboard/repository.py`.
- Produces in `src/dashboard/app.py`:
  - `def build_dashboard_payload(repo: DashboardRepository, metadata_path: str | Path, now: datetime | None = None) -> dict[str, Any]`
  - `def create_app(settings: Settings, repo: DashboardRepository | None = None, now_fn: Callable[[], datetime] = datetime.now) -> FastAPI`
  - Routes:
    - `GET /` — renders `dashboard.html` with `poll_seconds` and initial `payload`
    - `GET /api/dashboard` — returns JSON payload (`server_time`, `status`, `thresholds`, `active_stay`, `stays`, `chart_points`, `model_sync`)
    - `GET /config` — renders `config.html` with `plates`, `thresholds`, `model_sync`, `ok`, `error`
    - `POST /config/thresholds` — form fields `yellow_minutes`, `red_minutes` → validates ints and `0 < yellow < red`, saves, redirects `303` to `/config?ok=...` or `/config?error=...`
    - `POST /config/plates` — form field `plate` → adds plate, redirects `303` to `/config?ok=...` or `/config?error=...`
    - `POST /config/plates/{plate}/delete` — deletes plate, redirects `303` to `/config?ok=...` or `/config?error=...`

- [ ] **Step 1: Write failing tests in `tests/test_dashboard_app.py`**

Use a lightweight fake repository implementing the `DashboardRepository` methods plus `fastapi.testclient.TestClient`:
- `test_api_dashboard_idle_state`: no active stay → `status == "idle"`, `active_stay is None`, `server_time` ISO string present.
- `test_api_dashboard_active_stay_and_ordering`: active stay 42 min with 30/60 thresholds → `status == "yellow"`, `elapsed_seconds == 2520`, `stays` ordered newest-first, `chart_points` ordered oldest-first with `is_active` flag on the ongoing stay.
- `test_api_dashboard_reports_model_unavailable`: missing `MODEL_METADATA_PATH` returns HTTP 200 with `model_sync.status == "unavailable"`.
- `test_dashboard_html_renders`: `GET /` returns 200 HTML containing `"TruckTime"` and `"chart.umd.min.js"`.
- `test_config_html_shows_mismatch_banner_and_plates`: `GET /config` returns 200 HTML listing DB plates and mismatch plates when diverged.
- `test_config_post_thresholds_valid_and_invalid`: valid `20`/`45` updates repo and redirects to `/config?ok=...`; invalid `45`/`20` or `"abc"` does not mutate repo and redirects to `/config?error=...`.
- `test_config_post_add_and_delete_plate`: valid add normalizes to uppercase and redirects with `ok`; duplicate or invalid plate redirects with `error`; delete removes plate and redirects with `ok`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_dashboard_app.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.dashboard.app'`.

- [ ] **Step 3: Implement `src/dashboard/app.py`**

Create `build_dashboard_payload()` and `create_app()` with `Jinja2Templates` pointing at `src/dashboard/templates` and `StaticFiles` mounted at `/static` pointing at `src/dashboard/static`. (Minimal placeholder templates can be created in Task 4; for this step, wait until Task 4 to run HTML rendering assertions, or include minimal stubs—prefer implementing Task 4 right after and verifying together.) Format duration labels cleanly (`"42 min"`, `"1 h 08 min"`, `"<1 min"`).

- [ ] **Step 4: Run API tests (and full `test_dashboard_app.py` once Task 4 adds templates)**

Run: `python -m pytest tests/test_dashboard_app.py -k "api_dashboard or post_" -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/dashboard/app.py tests/test_dashboard_app.py
git commit -m "feat: add FastAPI app and JSON/config routes for dashboard"
```

---

### Task 4: Andon templates, industrial CSS, JS & vendored Chart.js

**Files:**
- Create: `src/dashboard/static/chart.umd.min.js`
- Create: `src/dashboard/static/style.css`
- Create: `src/dashboard/static/dashboard.js`
- Create: `src/dashboard/templates/dashboard.html`
- Create: `src/dashboard/templates/config.html`

**Interfaces:**
- Consumes: `GET /api/dashboard` JSON payload (`server_time`, `status`, `thresholds`, `active_stay`, `stays`, `chart_points`, `model_sync`), `/config` context (`plates`, `thresholds`, `model_sync`, `ok`, `error`), and POST endpoints `/config/thresholds`, `/config/plates`, `/config/plates/{plate}/delete`.
- Uses semantic colors from spec/design: bg `#0B0F14`, surface `#131922`, border `#232C3B`, green `#22C55E`, yellow `#F59E0B`, red `#EF4444`, idle `#64748B`.

- [ ] **Step 1: Vendor `chart.umd.min.js`**

Download the latest stable Chart.js v4 UMD minified build directly into `src/dashboard/static/chart.umd.min.js` (no CDN links in any template). Verify the file is non-empty and contains `Chart`.

- [ ] **Step 2: Create `src/dashboard/static/style.css`**

Dark industrial Andon layout matching the 1920x1080 zero-scroll kiosk design:
- Compact header bar (~56px), live dot, clock, discreet gear icon to `/config`, tiny amber badge when `model_sync.status !== "ok"`.
- Hero card with color-coded left/top accent border, tinted status pill (`EN PLANTA` / `SIN CAMIÓN EN PLANTA`), huge monospace plate & live waiting timer (`tabular-nums`), horizontal progress bar with yellow/red threshold markers.
- 2-column bottom grid (~55% chart / ~45% table), 4 columns: `Patente`, `Llegada`, `Partida`, `Duración`.
- Centered max-width (~920px) `/config` layout with warning banner, visual threshold bar, inline plate add form, and plate list table with delete button.

- [ ] **Step 3: Create `src/dashboard/templates/dashboard.html` and `src/dashboard/static/dashboard.js`**

- `dashboard.html` injects initial `window.TRUCKTIME_POLL_SECONDS` and renders static structure referencing `/static/style.css`, `/static/chart.umd.min.js`, and `/static/dashboard.js`.
- `dashboard.js`:
  - Fetches `/api/dashboard` immediately and every `TRUCKTIME_POLL_SECONDS * 1000` ms, retrying silently on transient errors.
  - Tracks `elapsed_seconds` synced to the response timestamp and increments the live timer every 1 second, updating status color class (`idle`/`green`/`yellow`/`red`) and progress bar width dynamically as thresholds are crossed.
  - Updates the Chart.js line chart with `chart_points` and dashed horizontal reference lines for `yellow_minutes` and `red_minutes`, highlighting the active stay point.
  - Re-renders the 4-column table (`Patente`, `Llegada`, `Partida`, `Duración`) safely via `textContent` (no `innerHTML` injection of plate strings).
  - Updates the live indicator ("Actualizado hace X s") and header clock.

- [ ] **Step 4: Create `src/dashboard/templates/config.html`**

- Header with "Configuración — TruckTime" and "← Volver al Dashboard" link.
- Flash messages for `ok` and `error` query params.
- Warning banner when `model_sync.status == "mismatch"` (listing `missing_in_model` and `extra_in_model`) or `model_sync.status == "unavailable"`.
- Thresholds form (`POST /config/thresholds`) with visual green/yellow/red preview bar and numeric inputs for `yellow_minutes` and `red_minutes`.
- Valid plates section: add form (`POST /config/plates`, `maxlength="7"`, uppercase CSS) and table showing each plate, optional badge if missing from model, and delete button (`POST /config/plates/{plate}/delete`).

- [ ] **Step 5: Run all dashboard tests**

Run: `python -m pytest tests/test_dashboard_app.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/dashboard/static/ src/dashboard/templates/
git commit -m "feat: add industrial Andon templates, styles, JS, and vendored Chart.js"
```

---

### Task 5: Wire dashboard into `src/__main__.py`, update docs & full verification

**Files:**
- Modify: `src/__main__.py`
- Modify: `README.md`
- Test: `tests/test_dashboard_app.py` (add shutdown wiring test)

**Interfaces:**
- Consumes: `create_app` from `src/dashboard/app.py`; `Settings.dashboard_host`, `Settings.dashboard_port` from `src/config.py`.
- Produces in `src/__main__.py`:
  - `def start_dashboard_server(settings: Settings) -> tuple[uvicorn.Server, threading.Thread]` — builds `uvicorn.Config(app, host=settings.dashboard_host, port=settings.dashboard_port, log_config=None)`, instantiates `uvicorn.Server`, overrides `server.install_signal_handlers = lambda: None`, starts a daemon thread running `server.run()`, and returns `(server, thread)`.

- [ ] **Step 1: Write failing test for `start_dashboard_server` in `tests/test_dashboard_app.py`**

Verify that calling `start_dashboard_server` with an ephemeral/mocked `Settings` starts a background thread with `install_signal_handlers` disabled and stops cleanly when `server.should_exit = True` and `thread.join(timeout=5)` is called (mock `uvicorn.Server.run` so no real port is bound in unit tests).

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_dashboard_app.py::test_start_dashboard_server_stops_cleanly -v`
Expected: FAIL with `ImportError: cannot import name 'start_dashboard_server'`.

- [ ] **Step 3: Update `src/__main__.py` and `README.md`**

- In `src/__main__.py`, add `start_dashboard_server(settings)` and call it inside `main()` before `service.run_forever(stop_event)`, with a `try ... finally` that sets `server.should_exit = True` and calls `thread.join(timeout=5.0)`.
- In `README.md`, add a short **Dashboard Andon** section noting that `uv run trucktime` serves `/` and `/config` at `http://127.0.0.1:11702` and add the 4 new env vars to the table.

- [ ] **Step 4: Run full test suite, lint, format check, and type check**

Run: `python -m pytest -v && ruff check . && ruff format --check . && ty check`
Expected: all tests PASS, zero ruff errors/diff, zero ty errors.

- [ ] **Step 5: Commit**

```bash
git add src/__main__.py README.md tests/test_dashboard_app.py
git commit -m "feat: run Andon dashboard alongside LPR scan loop on port 11702"
```

---

## Self-Review Check

- **Spec coverage:** Single command `uv run trucktime` (Task 5), port `11702` (Task 1/5), `dbo.TruckTime` table + defaults `30`/`60` + empty-table fallback (Task 1/2), `confirmacion` ignored (Task 2/3), active truck + live timer + green/yellow/red/idle (Task 3/4), 24h line chart + 4-column table (Task 3/4), `/config` plates CRUD + thresholds + model mismatch/unavailable warning (Task 2/3/4), vendored Chart.js (Task 4), thread-safe short-lived `pyodbc` connections (Task 2).
- **Review Focus coverage:** All 5 Review Focus items have explicit tests in Tasks 2 and 3.
- **Type/signature consistency:** `ThresholdConfig`, `DashboardStay`, `ModelSyncStatus`, `DuplicatePlateError`, `DashboardRepository`, `create_app`, `build_dashboard_payload`, `start_dashboard_server` match across all tasks.
