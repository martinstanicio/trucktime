# TruckTime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build **TruckTime**, a CPU-only Python service managed with `uv` that periodically scans an IP camera (RTSP) in a dispatch bay, reads Argentine trailer license plates (stripping `101`), manages arrival/provisional-exit/15-minute-grace/confirmation state, self-improves via a known-plates text catalog, and persists stays in Microsoft SQL Server 2023.

**Architecture:** A modular single-process Python service (`src/trucktime/`) running natively on Windows Server (no Docker, no GPU). Each `SCAN_INTERVAL_SECONDS` (default 60s), `RtspCameraReader` grabs a short burst of frames, `PlateRecognizer` runs CPU ONNX plate detection + `fast-plate-ocr` over the full image, `plate_validator` normalizes/validates Argentine plates (`AA000AA` / `AAA000`) with OCR-confusion fuzzy matching against `patentes_conocidas`, and `TruckStateMachine` updates `despachos_camiones` in SQL Server via `SqlServerRepository`.

**Tech Stack:** Python 3.11/3.12, `uv`, `opencv-python-headless`, `onnxruntime` (CPU), `open-image-models` (or `fast-alpr` ONNX detector) + `fast-plate-ocr`, `pyodbc` (ODBC Driver 18 for SQL Server), `pydantic-settings`, `structlog`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-11-trucktime-lpr-design.md`

## Global Constraints

- Target OS: Windows Server, no Docker, managed with `uv` (internet access available).
- Execution: 100% CPU (`onnxruntime` CPUExecutionProvider only, no GPU dependencies).
- Full-frame analysis: no ROI crop; entire camera image is analyzed, picking largest-area/highest-confidence plate if multiple appear.
- Argentine plates only: `AA000AA` (Mercosur, 7 chars) and `AAA000` (legacy, 6 chars); `101` trailer prefix MUST be stripped and never stored.
- Cold start: no external dataset or image storage; `patentes_conocidas` starts empty and populates only from high-confidence reads.
- Configurability: all numeric parameters and thresholds configurable via `.env` with defaults (`SCAN_INTERVAL_SECONDS=60`, `CONFIRMATION_SECONDS=900`, `FRAMES_PER_SCAN=3`, `FRAME_CAPTURE_INTERVAL_MS=300`, etc.).
- Database: Microsoft SQL Server 2023; main table has `ID`, `patente`, `hora_llegada`, `hora_salida`, `confirmacion`.

## Review Focus

- `101` prefix with OCR confusion (`1O1AA123BB`, `I01AAA123`) -> stripped cleanly to `AA123BB` / `AAA123` (pinned in Task 2).
- Ambiguous fuzzy-match tie (`AB123CD` and `AB123CE` both at distance 1 from `AB123C0`) -> returns `None` rather than guessing (pinned in Task 2).
- Camera disconnect or frozen stream during active stay -> `capture_burst()` returns `None` and `TruckTimeService` skips state transitions so `hora_salida` is NOT falsely marked (pinned in Task 5 & Task 7).
- Distinct plate arriving during 15-min grace window -> immediately confirms previous provisional exit (`confirmacion=1`), so if original truck returns within 15 min it creates a new stay (`INSERT`) rather than clearing `hora_salida` (pinned in Task 4).
- Noisy burst frames (e.g. 2 frames read `AA123BB` high conf, 1 frame misreads or is blank) -> consensus selects `AA123BB` with high confidence (pinned in Task 6).

---

## File Structure

- `pyproject.toml`: `uv` project metadata, Python `>=3.11,<3.13`, runtime & test dependencies.
- `.env.example`: Complete environment variable template with all configurable defaults.
- `sql/001_init.sql`: SQL Server 2023 DDL for `despachos_camiones`, indexes, and `patentes_conocidas`.
- `src/trucktime/__init__.py`: Package marker.
- `src/trucktime/config.py`: `Settings` (`pydantic-settings`) loading `.env` with typed defaults.
- `src/trucktime/plate_validator.py`: `101` prefix stripping, positional OCR confusion normalization, regex validation, and weighted Damerau-Levenshtein fuzzy matching.
- `src/trucktime/repository.py`: `DispatchRepository` protocol, `StayRecord` dataclass, and `SqlServerRepository` (`pyodbc`).
- `src/trucktime/state_machine.py`: `TruckStateMachine` handling arrival, provisional exit, 15-min grace reversal, expiration/distinct-plate confirmation, and startup recovery.
- `src/trucktime/camera.py`: `RtspCameraReader` for resilient RTSP burst capture, frozen-frame detection, and exponential-backoff reconnection.
- `src/trucktime/lpr.py`: `PlateRecognizer` running CPU ONNX plate detection + CLAHE preprocessing + `fast-plate-ocr` + burst consensus.
- `src/trucktime/service.py`: `TruckTimeService` main polling loop, signal handling, and structured logging.
- `src/trucktime/__main__.py`: CLI entrypoint (`python -m trucktime`).
- `tests/test_config.py`, `tests/test_plate_validator.py`, `tests/test_repository.py`, `tests/test_state_machine.py`, `tests/test_camera.py`, `tests/test_lpr.py`, `tests/test_service.py`.

---

### Task 1: Project Scaffolding, SQL Schema, and Configuration

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `sql/001_init.sql`
- Create: `src/trucktime/__init__.py`
- Create: `src/trucktime/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `Settings` in `trucktime.config` with attributes `rtsp_url: str`, `sql_connection_str: str`, `dispatch_table_name: str = "despachos_camiones"`, `known_plates_table_name: str = "patentes_conocidas"`, `scan_interval_seconds: int = 60`, `confirmation_seconds: int = 900`, `frames_per_scan: int = 3`, `frame_capture_interval_ms: int = 300`, `ocr_high_confidence: float = 0.85`, `ocr_medium_confidence: float = 0.55`, `max_fuzzy_distance: int = 1`, `rtsp_retry_delay_seconds: int = 5`, `rtsp_max_retry_delay_seconds: int = 60`, `log_level: str = "INFO"`.

- [ ] **Step 1: Initialize `pyproject.toml`, `.env.example`, `sql/001_init.sql`, and `src/trucktime/__init__.py`**
  - Create `pyproject.toml` configured for `uv` (`requires-python = ">=3.11,<3.13"`), runtime deps: `opencv-python-headless`, `onnxruntime`, `fast-alpr[onnx]`, `pyodbc`, `pydantic-settings`, `structlog`; dev deps: `pytest`, `pytest-mock`.
  - Create `sql/001_init.sql` with `CREATE TABLE despachos_camiones` (`ID BIGINT IDENTITY(1,1) PRIMARY KEY`, `patente VARCHAR(7) NOT NULL`, `hora_llegada DATETIME2(0) NOT NULL`, `hora_salida DATETIME2(0) NULL`, `confirmacion BIT NOT NULL DEFAULT 0`), indexes `IX_despachos_confirmacion_salida` and `IX_despachos_patente_llegada`, and `CREATE TABLE patentes_conocidas` (`patente VARCHAR(7) PRIMARY KEY`, `total_visitas INT NOT NULL DEFAULT 1`, `ultima_vez_vista DATETIME2(0) NOT NULL`).
  - Run `uv sync` to verify dependency resolution in CPU-only environment.

- [ ] **Step 2: Write the failing test in `tests/test_config.py`**

```python
from trucktime.config import Settings


def test_settings_defaults(monkeypatch):
    monkeypatch.setenv("RTSP_URL", "rtsp://cam/stream")
    monkeypatch.setenv(
        "SQL_CONNECTION_STR",
        "Driver={ODBC Driver 18 for SQL Server};Server=localhost;Database=trucktime;",
    )
    s = Settings(_env_file=None)
    assert s.scan_interval_seconds == 60
    assert s.confirmation_seconds == 900
    assert s.frames_per_scan == 3
    assert s.frame_capture_interval_ms == 300
    assert s.ocr_high_confidence == 0.85
    assert s.ocr_medium_confidence == 0.55
    assert s.max_fuzzy_distance == 1


def test_settings_override_from_env(monkeypatch):
    monkeypatch.setenv("RTSP_URL", "rtsp://cam/stream")
    monkeypatch.setenv("SQL_CONNECTION_STR", "Driver=ODBC;Server=localhost;")
    monkeypatch.setenv("SCAN_INTERVAL_SECONDS", "30")
    monkeypatch.setenv("CONFIRMATION_SECONDS", "600")
    s = Settings(_env_file=None)
    assert s.scan_interval_seconds == 30
    assert s.confirmation_seconds == 600
```

- [ ] **Step 3: Run test to verify it fails**
  - Run: `uv run pytest tests/test_config.py -v`
  - Expected: FAIL with `ModuleNotFoundError: No module named 'trucktime'`

- [ ] **Step 4: Implement `Settings(BaseSettings)` in `src/trucktime/config.py`**
  - Use `pydantic_settings.BaseSettings` with `model_config = SettingsConfigDict(env_file=".env", extra="ignore")` and field validators ensuring positive intervals/counts and `0.0 <= ocr_medium_confidence < ocr_high_confidence <= 1.0`.

- [ ] **Step 5: Run test to verify it passes and commit**
  - Run: `uv run pytest tests/test_config.py -v`
  - Expected: PASS
  - Commit: `git add pyproject.toml .env.example sql/001_init.sql src/trucktime/__init__.py src/trucktime/config.py tests/test_config.py && git commit -m "chore: scaffold project, sql schema, and settings"`

---

### Task 2: Argentine Plate Validator & Self-Improving Fuzzy Matcher

**Files:**
- Create: `src/trucktime/plate_validator.py`
- Test: `tests/test_plate_validator.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class PlateValidationResult`: `plate: str | None`, `is_high_confidence: bool`, `used_fuzzy_match: bool`
  - `strip_trailer_prefix(raw_text: str) -> str`
  - `normalize_argentine_plate(raw_text: str) -> str | None`
  - `resolve_plate(raw_text: str, confidence: float, known_plates: Sequence[str], high_conf: float = 0.85, medium_conf: float = 0.55, max_distance: int = 1) -> PlateValidationResult`

- [ ] **Step 1: Write the failing tests in `tests/test_plate_validator.py`**

```python
from trucktime.plate_validator import normalize_argentine_plate, resolve_plate


def test_mercosur_and_legacy_plates():
    assert normalize_argentine_plate("aa 123 bb") == "AA123BB"
    assert normalize_argentine_plate("ABC-456") == "ABC456"


def test_strip_101_trailer_prefix_including_ocr_confusions():
    assert normalize_argentine_plate("101 AA123BB") == "AA123BB"
    assert normalize_argentine_plate("1O1AA123BB") == "AA123BB"
    assert normalize_argentine_plate("I01 ABC456") == "ABC456"
    assert normalize_argentine_plate("10I-ABC456") == "ABC456"


def test_positional_ocr_confusion_correction():
    assert normalize_argentine_plate("AA1Z3BB") == "AA123BB"
    assert normalize_argentine_plate("A81238B") == "AB123BB"
    assert normalize_argentine_plate("AB0O0CD") == "AB000CD"


def test_resolve_plate_high_confidence_no_fuzzy():
    res = resolve_plate("AA123BB", 0.92, known_plates=[])
    assert res.plate == "AA123BB"
    assert res.is_high_confidence is True
    assert res.used_fuzzy_match is False


def test_resolve_plate_medium_confidence_fuzzy_match():
    res = resolve_plate("AA128BB", 0.70, known_plates=["AA123BB", "XY999ZZ"], max_distance=1)
    assert res.plate == "AA123BB"
    assert res.is_high_confidence is False
    assert res.used_fuzzy_match is True


def test_resolve_plate_ambiguous_tie_rejected():
    res = resolve_plate("AB123C0", 0.70, known_plates=["AB123CD", "AB123CE"], max_distance=1)
    assert res.plate is None
    assert res.used_fuzzy_match is False


def test_resolve_plate_low_confidence_rejected():
    res = resolve_plate("AA123BB", 0.40, known_plates=["AA123BB"])
    assert res.plate is None
```

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `uv run pytest tests/test_plate_validator.py -v`
  - Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/trucktime/plate_validator.py`**
  - Implement `strip_trailer_prefix`: uppercase, strip non-alphanumeric; if length is 9 or 10 and starts with `101`, `1O1`, `I01`, `10I`, strip first 3 chars.
  - Implement `normalize_argentine_plate`: apply positional letter/digit coercion maps (`DIGIT_TO_LETTER`, `LETTER_TO_DIGIT`) for 7-char (`LLNNNLL`) and 6-char (`LLLNNN`), then validate against `^[A-Z]{2}\d{3}[A-Z]{2}$` or `^[A-Z]{3}\d{3}$`.
  - Implement `resolve_plate`: if `confidence >= high_conf` and normalized plate is valid, return high-confidence result; if `medium_conf <= confidence < high_conf` and normalized plate is valid, compute OCR-weighted Damerau-Levenshtein distance against same-length `known_plates` within `max_distance`; accept only if there is a unique minimum-distance candidate (reject ties).

- [ ] **Step 4: Run tests to verify they pass and commit**
  - Run: `uv run pytest tests/test_plate_validator.py -v`
  - Expected: PASS
  - Commit: `git add src/trucktime/plate_validator.py tests/test_plate_validator.py && git commit -m "feat: add Argentine plate validator and fuzzy matcher"`

---

### Task 3: SQL Server Repository

**Files:**
- Create: `src/trucktime/repository.py`
- Test: `tests/test_repository.py`

**Interfaces:**
- Produces:
  - `@dataclass class StayRecord`: `id: int`, `patente: str`, `hora_llegada: datetime`, `hora_salida: datetime | None`, `confirmacion: bool`
  - `class DispatchRepository(Protocol)` with methods:
    - `get_open_stay() -> StayRecord | None`
    - `get_reversible_exit(patente: str, now: datetime, confirmation_seconds: int) -> StayRecord | None`
    - `insert_arrival(patente: str, now: datetime) -> int`
    - `mark_exit(stay_id: int, now: datetime, confirmed: bool = False) -> None`
    - `clear_exit(stay_id: int) -> None`
    - `confirm_expired_exits(now: datetime, confirmation_seconds: int) -> int`
    - `confirm_all_pending_exits() -> int`
    - `get_known_plates() -> list[str]`
    - `upsert_known_plate(patente: str, now: datetime) -> None`
  - `class SqlServerRepository` implementing `DispatchRepository` via `pyodbc`.

- [ ] **Step 1: Write the failing tests in `tests/test_repository.py`**
  - Mock `pyodbc.connect` to test `SqlServerRepository` SQL queries and parameter bindings for: `get_open_stay`, `get_reversible_exit` (verifying it checks no newer row exists after `hora_salida` and `DATEDIFF(SECOND, hora_salida, ?) < ?`), `insert_arrival` (returns `SCOPE_IDENTITY()`), `mark_exit`, `clear_exit`, `confirm_expired_exits`, `confirm_all_pending_exits`, `get_known_plates`, and `upsert_known_plate` (`MERGE`).

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `uv run pytest tests/test_repository.py -v`
  - Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/trucktime/repository.py`**
  - Validate table names against `^[A-Za-z_][A-Za-z0-9_]*$` on init to prevent SQL injection.
  - Implement parameterized T-SQL queries with `autocommit=False` and explicit `commit()` / `rollback()` context management.

- [ ] **Step 4: Run tests to verify they pass and commit**
  - Run: `uv run pytest tests/test_repository.py -v`
  - Expected: PASS
  - Commit: `git add src/trucktime/repository.py tests/test_repository.py && git commit -m "feat: add SQL Server repository for dispatch stays and known plates"`

---

### Task 4: Dispatch Stay State Machine

**Files:**
- Create: `src/trucktime/state_machine.py`
- Test: `tests/test_state_machine.py`

**Interfaces:**
- Consumes: `DispatchRepository`, `StayRecord` from `trucktime.repository`
- Produces:
  - `class TruckStateMachine`:
    - `__init__(self, repo: DispatchRepository, confirmation_seconds: int = 900)`
    - `process_scan(self, detected_plate: str | None, now: datetime, is_high_confidence: bool = False) -> None`

- [ ] **Step 1: Write the failing tests in `tests/test_state_machine.py`**
  - Use an in-memory `FakeRepository` implementing `DispatchRepository` to test:
    1. `test_new_arrival_inserts_open_stay`: no open stay + `AA123BB` -> `insert_arrival` (`confirmacion=False`).
    2. `test_same_plate_keeps_stay_open`: open stay `AA123BB` + `AA123BB` -> no exit marked.
    3. `test_no_plate_marks_provisional_exit`: open stay `AA123BB` + `None` -> `mark_exit(confirmed=False)`.
    4. `test_same_plate_within_grace_clears_exit`: `AA123BB` exited 10 min ago (`confirmacion=False`), no other plate since -> `AA123BB` detected -> `clear_exit` called, no new row inserted.
    5. `test_same_plate_after_grace_expires_creates_new_stay`: `AA123BB` exited 16 min ago -> confirmed (`confirmacion=True`) and new row inserted for `AA123BB`.
    6. `test_distinct_plate_during_grace_confirms_previous_and_prevents_reversal`: `AA123BB` exits at t=0, `CC456DD` arrives at t=3m (`AA123BB` gets `confirmacion=True`), `CC456DD` exits at t=6m, `AA123BB` returns at t=10m -> `AA123BB` creates a **new** stay (`INSERT`), does NOT clear the first stay's exit.
    7. `test_direct_plate_swap_confirms_old_and_opens_new`: open stay `AA123BB` + scan reads `CC456DD` -> `AA123BB` marked exited with `confirmed=True`, `CC456DD` inserted.
    8. `test_high_confidence_updates_known_plates`: `is_high_confidence=True` calls `upsert_known_plate`.

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `uv run pytest tests/test_state_machine.py -v`
  - Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `TruckStateMachine` in `src/trucktime/state_machine.py`**
  - On each `process_scan`:
    1. First call `repo.confirm_expired_exits(now, self.confirmation_seconds)`.
    2. Check `open_stay = repo.get_open_stay()`.
    3. Apply transitions per spec Section 6 (open stay vs no open stay, provisional exit, distinct-plate immediate confirmation, grace reversal).
    4. If `detected_plate` and `is_high_confidence`, call `repo.upsert_known_plate(detected_plate, now)`.

- [ ] **Step 4: Run tests to verify they pass and commit**
  - Run: `uv run pytest tests/test_state_machine.py -v`
  - Expected: PASS
  - Commit: `git add src/trucktime/state_machine.py tests/test_state_machine.py && git commit -m "feat: add dispatch stay state machine with 15-min grace logic"`

---

### Task 5: Resilient RTSP Camera Reader

**Files:**
- Create: `src/trucktime/camera.py`
- Test: `tests/test_camera.py`

**Interfaces:**
- Produces:
  - `class RtspCameraReader`:
    - `__init__(self, rtsp_url: str, frames_per_scan: int = 3, frame_interval_ms: int = 300, retry_delay_s: int = 5, max_retry_delay_s: int = 60)`
    - `capture_burst(self) -> list[np.ndarray] | None` (returns `None` if camera unreachable or stream frozen)
    - `close(self) -> None`

- [ ] **Step 1: Write the failing tests in `tests/test_camera.py`**
  - Mock `cv2.VideoCapture` to test:
    1. `test_capture_burst_returns_frames`: returns `frames_per_scan` valid frames.
    2. `test_capture_burst_returns_none_on_disconnect`: `isOpened() == False` or `read()` fails -> returns `None` and triggers reconnect backoff.
    3. `test_capture_burst_detects_frozen_stream`: all frames in burst are byte-identical (and identical to previous scan's last frame) -> forces reconnect and returns `None`.

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `uv run pytest tests/test_camera.py -v`
  - Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `RtspCameraReader` in `src/trucktime/camera.py`**
  - Flush stale buffered frames with `cap.grab()` before capturing the burst, capture `frames_per_scan` frames spaced by `frame_interval_ms`, detect identical-frame freeze via fast hash (`hashlib.blake2b` on downsampled or raw bytes), and manage exponential backoff on failure.

- [ ] **Step 4: Run tests to verify they pass and commit**
  - Run: `uv run pytest tests/test_camera.py -v`
  - Expected: PASS
  - Commit: `git add src/trucktime/camera.py tests/test_camera.py && git commit -m "feat: add resilient RTSP burst camera reader"`

---

### Task 6: CPU ONNX License Plate Recognizer (Full-Frame + Burst Consensus)

**Files:**
- Create: `src/trucktime/lpr.py`
- Test: `tests/test_lpr.py`

**Interfaces:**
- Consumes: `resolve_plate`, `PlateValidationResult` from `trucktime.plate_validator`
- Produces:
  - `@dataclass(frozen=True) class PlateDetection`: `text: str`, `confidence: float`, `area: float`
  - `class PlateRecognizer`:
    - `__init__(self, high_conf: float = 0.85, medium_conf: float = 0.55, max_fuzzy_distance: int = 1)`
    - `recognize_burst(self, frames: Sequence[np.ndarray], known_plates: Sequence[str]) -> PlateValidationResult`

- [ ] **Step 1: Write the failing tests in `tests/test_lpr.py`**
  - Mock the underlying ONNX detector/OCR backend to test:
    1. `test_selects_largest_area_when_multiple_plates_in_frame`: frame has 2 detections -> picks larger area.
    2. `test_burst_consensus_picks_majority_high_confidence`: 2 frames read `AA123BB` (0.90), 1 frame reads `AA128BB` (0.60) -> returns `AA123BB` (`is_high_confidence=True`).
    3. `test_empty_burst_or_no_detections_returns_none`: returns `PlateValidationResult(plate=None, is_high_confidence=False, used_fuzzy_match=False)`.

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `uv run pytest tests/test_lpr.py -v`
  - Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `PlateRecognizer` in `src/trucktime/lpr.py`**
  - Initialize `fast_alpr.ALPR` with CPU-only ONNX providers (`providers=["CPUExecutionProvider"]`), apply CLAHE contrast enhancement on grayscale/L-channel if needed, run over full frame, pick largest bounding-box area detection per frame, validate via `resolve_plate`, and aggregate across burst frames by weighted vote (count + max confidence).

- [ ] **Step 4: Run tests to verify they pass and commit**
  - Run: `uv run pytest tests/test_lpr.py -v`
  - Expected: PASS
  - Commit: `git add src/trucktime/lpr.py tests/test_lpr.py && git commit -m "feat: add CPU-only ONNX plate recognizer with burst consensus"`

---

### Task 7: Main Service Loop & Entrypoint

**Files:**
- Create: `src/trucktime/service.py`
- Create: `src/trucktime/__main__.py`
- Test: `tests/test_service.py`

**Interfaces:**
- Consumes: `Settings`, `SqlServerRepository`, `TruckStateMachine`, `RtspCameraReader`, `PlateRecognizer`
- Produces:
  - `class TruckTimeService`:
    - `run_once(self, now: datetime | None = None) -> None`
    - `run_forever(self) -> None`

- [ ] **Step 1: Write the failing tests in `tests/test_service.py`**
  - Mock camera, recognizer, and repository to test:
    1. `test_run_once_skips_state_machine_when_camera_returns_none`: `capture_burst() -> None` does NOT call `state_machine.process_scan` (no false exit on camera outage).
    2. `test_run_once_passes_recognized_plate_to_state_machine`: `capture_burst()` returns frames, `recognize_burst()` returns `AA123BB` -> `process_scan("AA123BB", now, is_high_confidence=True)` is called.

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `uv run pytest tests/test_service.py -v`
  - Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/trucktime/service.py` and `src/trucktime/__main__.py`**
  - Configure `structlog`, run `run_once()` every `settings.scan_interval_seconds`, handle `SIGINT`/`SIGTERM` cleanly, and close camera/DB resources on exit.

- [ ] **Step 4: Run full test suite and commit**
  - Run: `uv run pytest -v`
  - Expected: All tests PASS
  - Commit: `git add src/trucktime/service.py src/trucktime/__main__.py tests/test_service.py && git commit -m "feat: add TruckTimeService loop and CLI entrypoint"`
