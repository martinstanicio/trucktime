# Custom Neural Network Plate Classifier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace TruckTime's pretrained `fast-alpr`/OCR/fuzzy-matching pipeline with a custom-trained ONNX CNN classifier (`plate_classifier.onnx` + `plate_classifier.json`), a local/Colab training CLI (`src/train.py`), and exact-match validation against a new SQL Server table `dbo.patentes (patente VARCHAR(7))`, while preserving RTSP capture, the 15-minute grace-period state machine, and `dbo.despachos_camiones`.

**Architecture:** Production inference (`src/lpr.py`) loads a portable ONNX model and its JSON metadata via a shared preprocessing module (`src/model_io.py`), averages softmax probabilities across each RTSP burst, checks confidence against a threshold (overridable via `.env`), and accepts a prediction only on exact match with `dbo.patentes`. Training (`src/train.py` + `src/dataset.py`) lives under an optional `train` dependency group (`torch`, `torchvision`, `scikit-learn`) so production remains lightweight CPU-only `onnxruntime`; training streams 4K images from a flat timestamp-labeled folder, splits by temporal session to avoid leakage, supports CUDA+AMP (Colab T4) and CPU, calibrates the confidence threshold on validation, and exports verified ONNX + JSON artifacts.

**Tech Stack:** Python 3.11–3.12 (`uv`, `pytest`, `ruff`, `ty`), `opencv-python-headless`, `onnxruntime`, `numpy`, `pyodbc`, `pydantic-settings`, `structlog`; optional `train` extras: `torch`, `torchvision`, `scikit-learn`.

**Spec:** `docs/superpowers/specs/2026-12-17-custom-nn-plate-classifier-design.md`

## Global Constraints

- Production runtime must remain 100% CPU-only (`onnxruntime` `CPUExecutionProvider`) with no `torch`/`torchvision`/`fast-alpr` dependency in `[project].dependencies`.
- All plate reads must be validated by **exact match** against `dbo.patentes (patente VARCHAR(7) PRIMARY KEY)`; predictions not in `dbo.patentes` must never be registered.
- Remove `fast-alpr`, OCR, CLAHE/gamma/contrast fallbacks, Argentine regex/normalization, `101` trailer prefix stripping, fuzzy matching (`src/plate_validator.py`), and `patentes_conocidas` writes.
- Downstream stay logic (`src/camera.py`, arrival/provisional exit/15-min grace reversal/confirmation in `src/state_machine.py`, `dbo.despachos_camiones` schema, and `DEBUG` image saving in `src/service.py`) must remain functionally unchanged.
- Training must stream 4K images from disk (never load all uncompressed 4K frames into RAM) and support both GPU (CUDA + AMP FP16 + gradient accumulation) and CPU fallback.
- Verification commands across the repo: `python -m pytest -v`, `ruff check .`, `ruff format --check .`, `ty check`.

## Review Focus

- **Model/DB drift (plate deleted from `dbo.patentes` before retrain):** `PlateRecognizer.recognize_burst` must reject the prediction (`plate=None`) and emit a warning log (tested in Task 4).
- **Channel variants & invalid ROI bounds:** `preprocess_frame` must handle grayscale/BGRA frames and raise `ValueError` on out-of-range or inverted normalized ROI coordinates `[x1, y1, x2, y2]` (tested in Task 3).
- **Empty `valid_plates` or corrupt/failing frames in a burst:** `PlateRecognizer.recognize_burst` must return `RecognitionResult(plate=None, confidence=0.0)` without raising (tested in Task 4).
- **Messy dataset folders & single-session classes:** `parse_dataset_dir` must ignore non-matching filenames and plates > 7 chars with warnings, accept `.jpg`/`.jpeg`/`.png`, and `split_by_sessions` must fall back to a chronological 80/20 split when a class has only one temporal session (tested in Task 6).
- **Exact-match strictness (no case-folding or fuzzy match):** `PlateRecognizer.recognize_burst` must reject lowercase or 1-char-off predictions against `valid_plates` (tested in Task 4).

---

## File Structure

- `sql/001_init.sql` (modify): Replace `dbo.patentes_conocidas` with `dbo.patentes (patente VARCHAR(7) PRIMARY KEY)`.
- `sql/002_patentes.sql` (create): Idempotent migration script to add `dbo.patentes` on existing databases without dropping `dbo.patentes_conocidas`.
- `src/repository.py` (modify): Replace `known_plates_table`/`get_known_plates`/`upsert_known_plate` with `plates_table="patentes"` and `get_valid_plates() -> set[str]`.
- `src/state_machine.py` (modify): Remove `is_high_confidence` parameter and `upsert_known_plate` call.
- `src/config.py` (modify): Replace OCR/fuzzy/detector/known-plates settings with `plates_table_name`, `model_path`, `model_metadata_path`, `model_confidence_threshold`.
- `pyproject.toml` & `.env.example` (modify): Remove `fast-alpr[onnx]`, add `numpy`, add optional `train` dependencies and `trucktime-train` script, update `.env.example`.
- `src/model_io.py` (create): Shared `ModelMetadata` dataclass, JSON load/save, and `preprocess_frame` (ROI crop + resize + RGB + normalization + NCHW float32).
- `src/plate_validator.py` & `tests/test_plate_validator.py` (delete): Remove legacy Argentine OCR/101/fuzzy validator.
- `src/lpr.py` (rewrite): Minimal ONNX `PlateRecognizer` with burst softmax averaging, threshold check, and exact-match validation against `valid_plates`.
- `src/service.py` (modify): Wire `get_valid_plates()`, updated `PlateRecognizer`, and simplified `state_machine.process_scan`.
- `src/dataset.py` (create): Pure-Python dataset filename parser (`YYYYMMDDHHMMSS[-PATENTE].jpg`), session-grouped anti-leakage splitter, and validation threshold calibrator.
- `src/train.py` (create): PyTorch CPU/CUDA+AMP 2-phase transfer-learning CLI, ONNX exporter, and `onnxruntime` parity verifier.
- `shell.nix` (modify): Add `writeShellScriptBin "colab"` wrapper invoking `uvx --from google-colab-cli colab "$@"`.
- `README.md` (modify): Update architecture, SQL schema, `.env` reference, and local + `google-colab-cli` training & deployment workflow.

---

### Task 1: SQL Schema, Repository (`patentes`), and State Machine Cleanup

**Files:**
- Modify: `sql/001_init.sql:48-56`
- Create: `sql/002_patentes.sql`
- Modify: `src/repository.py:49-88,255-276`
- Modify: `src/state_machine.py:19-36`
- Modify: `tests/test_repository.py:33-40,234-262`
- Modify: `tests/test_state_machine.py:11-22,103-113,248-262`

**Interfaces:**
- Consumes: Existing `StayRecord` and `SqlServerRepository` connection/transaction machinery in `src/repository.py`.
- Produces:
  - `DispatchRepository.get_valid_plates(self) -> set[str]`
  - `SqlServerRepository(connection_str: str, dispatch_table: str = "despachos_camiones", plates_table: str = "patentes", idle_ping_seconds: float = 10.0)`
  - `TruckStateMachine.process_scan(self, detected_plate: str | None, now: datetime) -> None`

- [ ] **Step 1: Update repository and state-machine tests to assert the new `patentes` contract**

In `tests/test_repository.py`:
- Update `test_invalid_table_names_rejected` to pass `plates_table=bad_name`.
- Replace `test_get_known_plates` and `test_upsert_known_plate_uses_merge` with:
```python
def test_get_valid_plates(mock_odbc):
    _, conn, cursor = mock_odbc
    cursor.fetchall.return_value = [("AF894FG",), ("AF894FH",)]
    repo = SqlServerRepository("Driver=ODBC;")

    plates = repo.get_valid_plates()
    assert plates == {"AF894FG", "AF894FH"}
    sql = cursor.execute.call_args[0][0]
    assert "[patentes]" in sql
    assert "SELECT patente" in sql
    conn.commit.assert_called_once()
    assert not hasattr(repo, "upsert_known_plate")
```

In `tests/test_state_machine.py`:
- In `FakeRepository`, replace `known_plates` / `get_known_plates` / `upsert_known_plate` with `valid_plates: set[str]` and `get_valid_plates(self) -> set[str]`.
- Remove `test_high_confidence_updates_known_plates`.

- [ ] **Step 2: Run repository and state-machine tests to verify they fail**

Run: `python -m pytest tests/test_repository.py tests/test_state_machine.py -v`
Expected: FAIL (`SqlServerRepository` still expects `known_plates_table` and lacks `get_valid_plates`).

- [ ] **Step 3: Update SQL scripts, `src/repository.py`, and `src/state_machine.py`**

1. In `sql/001_init.sql`, replace the `dbo.patentes_conocidas` block with:
```sql
IF OBJECT_ID(N'dbo.patentes', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.patentes (
        patente VARCHAR(7) NOT NULL PRIMARY KEY
    );
END;
GO
```
2. Create `sql/002_patentes.sql` with `USE [trucktime]; GO` and the same idempotent `IF OBJECT_ID(N'dbo.patentes', N'U') IS NULL CREATE TABLE dbo.patentes (patente VARCHAR(7) NOT NULL PRIMARY KEY);`.
3. In `src/repository.py`:
   - In `DispatchRepository`, replace `get_known_plates` and `upsert_known_plate` with `def get_valid_plates(self) -> set[str]: ...`.
   - In `SqlServerRepository.__init__`, rename `known_plates_table: str = "patentes_conocidas"` to `plates_table: str = "patentes"` and store `self._plates_table = _validate_table_name(plates_table)`.
   - Replace `get_known_plates` and `upsert_known_plate` with `get_valid_plates(self) -> set[str]` querying `SELECT patente FROM [{self._plates_table}]` and returning `{str(row[0]) for row in cursor.fetchall()}`.
4. In `src/state_machine.py`:
   - Change `process_scan(self, detected_plate: str | None, now: datetime) -> None` (remove `is_high_confidence` and the `upsert_known_plate` call).

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_repository.py tests/test_state_machine.py -v`
Expected: PASS (all tests in both files pass).

- [ ] **Step 5: Commit**

```bash
git add sql/001_init.sql sql/002_patentes.sql src/repository.py src/state_machine.py tests/test_repository.py tests/test_state_machine.py
git commit -m "feat: replace patentes_conocidas with exact-match patentes table"
```

---

### Task 2: Configuration & Dependencies Update

**Files:**
- Modify: `pyproject.toml:10-30`
- Modify: `.env.example`
- Modify: `src/config.py:7-43`
- Modify: `tests/test_config.py`

**Interfaces:**
- Consumes: None.
- Produces:
  - `Settings.plates_table_name: str = "patentes"`
  - `Settings.model_path: str = "models/plate_classifier.onnx"`
  - `Settings.model_metadata_path: str = "models/plate_classifier.json"`
  - `Settings.model_confidence_threshold: float | None = None`

- [ ] **Step 1: Update `tests/test_config.py` for the new settings fields and bounds**

```python
def test_settings_defaults(monkeypatch):
    monkeypatch.setenv("RTSP_URL", "rtsp://cam/stream")
    monkeypatch.setenv(
        "SQL_CONNECTION_STR",
        "Driver={ODBC Driver 18 for SQL Server};Server=localhost;Database=trucktime;",
    )
    s = Settings(_env_file=None)
    assert s.dispatch_table_name == "despachos_camiones"
    assert s.plates_table_name == "patentes"
    assert s.scan_interval_seconds == 60
    assert s.confirmation_seconds == 900
    assert s.frames_per_scan == 3
    assert s.frame_capture_interval_ms == 300
    assert s.model_path == "models/plate_classifier.onnx"
    assert s.model_metadata_path == "models/plate_classifier.json"
    assert s.model_confidence_threshold is None
    assert s.rtsp_retry_delay_seconds == 5
    assert s.rtsp_max_retry_delay_seconds == 60
    assert s.log_level == "INFO"
    assert s.debug_images_dir == "out"
```
Add override test for `PLATES_TABLE_NAME`, `MODEL_PATH`, `MODEL_METADATA_PATH`, `MODEL_CONFIDENCE_THRESHOLD="0.82"`, and parametrized invalid bounds for `MODEL_CONFIDENCE_THRESHOLD` (`"-0.1"`, `"1.1"`) while removing the deleted OCR/fuzzy test cases.

- [ ] **Step 2: Run config tests to verify they fail**

Run: `python -m pytest tests/test_config.py -v`
Expected: FAIL (`Settings` lacks `plates_table_name`, `model_path`, `model_metadata_path`, `model_confidence_threshold`).

- [ ] **Step 3: Update `src/config.py`, `pyproject.toml`, and `.env.example`**

1. In `src/config.py`:
   - Remove `known_plates_table_name`, `ocr_high_confidence`, `ocr_medium_confidence`, `max_fuzzy_distance`, `detector_model`, and the OCR cross-field check in `_validate_cross_field_bounds`.
   - Add `plates_table_name: str = Field(default="patentes", min_length=1)`, `model_path: str = Field(default="models/plate_classifier.onnx", min_length=1)`, `model_metadata_path: str = Field(default="models/plate_classifier.json", min_length=1)`, `model_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)`.
2. In `pyproject.toml`:
   - Remove `"fast-alpr[onnx]"` from `dependencies`; add `"numpy"`.
   - Add `[project.optional-dependencies]` with `train = ["torch", "torchvision", "scikit-learn"]`.
   - Add `trucktime-train = "src.train:main"` under `[project.scripts]`.
3. Update `.env.example` replacing `KNOWN_PLATES_TABLE_NAME` and the OCR/detector variables with `PLATES_TABLE_NAME=patentes`, `MODEL_PATH=models/plate_classifier.onnx`, `MODEL_METADATA_PATH=models/plate_classifier.json`, and commented `# MODEL_CONFIDENCE_THRESHOLD=0.75`.

- [ ] **Step 4: Run config tests to verify they pass**

Run: `python -m pytest tests/test_config.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .env.example src/config.py tests/test_config.py
git commit -m "feat: update config and dependencies for custom ONNX model"
```

---

### Task 3: Shared Model Metadata & Frame Preprocessing (`src/model_io.py`)

**Files:**
- Create: `src/model_io.py`
- Create: `tests/test_model_io.py`

**Interfaces:**
- Consumes: `cv2`, `numpy`.
- Produces:
  - `ModelMetadata` dataclass (`schema_version: int`, `architecture: str`, `classes: tuple[str, ...]`, `none_class: str`, `input_width: int`, `input_height: int`, `roi: tuple[float, float, float, float] | None`, `mean: tuple[float, float, float]`, `std: tuple[float, float, float]`, `recommended_threshold: float`, `trained_at: str`, `metrics: dict[str, float]`)
  - `load_metadata(path: str | Path) -> ModelMetadata`
  - `save_metadata(metadata: ModelMetadata, path: str | Path) -> None`
  - `apply_roi(frame: np.ndarray, roi: tuple[float, float, float, float] | None) -> np.ndarray`
  - `preprocess_frame(frame: np.ndarray, metadata: ModelMetadata) -> np.ndarray` returning `float32` array of shape `(1, 3, input_height, input_width)`

- [ ] **Step 1: Write failing tests in `tests/test_model_io.py`**

Include tests for:
- `test_save_and_load_metadata_roundtrip(tmp_path)`: writes and reloads `ModelMetadata`, verifying all fields including `roi=(0.1, 0.2, 0.9, 0.8)` and `roi=None`.
- `test_load_metadata_rejects_invalid_roi_and_missing_none_class(tmp_path)`: asserts `ValueError` when `roi` has values outside `[0, 1]` or `x1 >= x2` / `y1 >= y2`, or when `none_class` is not in `classes`.
- `test_preprocess_frame_shape_dtype_and_channel_order()`: BGR frame `(100, 200, 3)` with constant color `(B=10, G=20, R=30)` produces `(1, 3, 36, 64)` `float32` where channel 0 corresponds to normalized R, channel 1 to G, channel 2 to B.
- `test_preprocess_frame_applies_normalized_roi_before_resize()`: frame with distinct colored quadrants and `roi=(0.5, 0.0, 1.0, 0.5)` produces output containing only the top-right quadrant values.
- `test_preprocess_frame_handles_grayscale_and_bgra()`: 2D `(64, 64)` grayscale and `(64, 64, 4)` BGRA frames both succeed and return `(1, 3, input_height, input_width)` `float32`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_model_io.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.model_io'`).

- [ ] **Step 3: Implement `src/model_io.py`**

Implement `ModelMetadata`, `save_metadata`, `load_metadata`, `apply_roi`, and `preprocess_frame`:
- Validate in `ModelMetadata.__post_init__`: `input_width > 0`, `input_height > 0`, `none_class in classes`, `0.0 <= recommended_threshold <= 1.0`, `len(mean) == 3`, `len(std) == 3` with all `std > 0`, and if `roi is not None`: 4 floats with `0.0 <= x1 < x2 <= 1.0` and `0.0 <= y1 < y2 <= 1.0`.
- `apply_roi`: converts normalized `(x1, y1, x2, y2)` to pixel slices `int(round(x1 * w))`..`int(round(x2 * w))` (clamped to ensure at least 1×1 px).
- `preprocess_frame`: normalizes 2D/1-ch/4-ch to 3-ch BGR → `apply_roi` → `cv2.resize(..., (input_width, input_height), interpolation=cv2.INTER_AREA)` → `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)` → `float32 / 255.0` → `(img - mean) / std` → `transpose(2, 0, 1)[None, ...]`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_model_io.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/model_io.py tests/test_model_io.py
git commit -m "feat: add shared model metadata schema and frame preprocessing"
```

---

### Task 4: ONNX Plate Classifier (`src/lpr.py`) & Legacy Removal

**Files:**
- Delete: `src/plate_validator.py`
- Delete: `tests/test_plate_validator.py`
- Modify: `src/lpr.py` (full rewrite)
- Modify: `tests/test_lpr.py` (full rewrite)

**Interfaces:**
- Consumes: `ModelMetadata`, `load_metadata`, `preprocess_frame` from `src/model_io.py`.
- Produces:
  - `RecognitionResult` frozen dataclass (`plate: str | None`, `confidence: float`)
  - `PlateRecognizer(model_path: str | Path = "models/plate_classifier.onnx", metadata_path: str | Path = "models/plate_classifier.json", confidence_threshold: float | None = None, session: Any | None = None, metadata: ModelMetadata | None = None)`
  - `PlateRecognizer.recognize_burst(self, frames: Sequence[np.ndarray], valid_plates: Collection[str]) -> RecognitionResult`

- [ ] **Step 1: Delete legacy validator files and write failing tests in `tests/test_lpr.py`**

Delete `src/plate_validator.py` and `tests/test_plate_validator.py`.
Write `tests/test_lpr.py` using a fake ONNX session (`get_inputs()[0].name == "input"`, `run(None, {"input": tensor}) -> [logits_array]`):
- `test_recognize_burst_returns_exact_match_plate()`: logits strongly favoring `"AF894FG"` with `valid_plates={"AF894FG", "AF894FH"}` returns `RecognitionResult(plate="AF894FG", confidence=pytest.approx(..., abs=1e-3))`.
- `test_recognize_burst_averages_softmax_across_burst()`: 3 frames where frame 1 is noisy (`AF894FH` slightly ahead) and frames 2–3 strongly favor `AF894FG` → soft-voting average selects `AF894FG`.
- `test_recognize_burst_returns_none_for_none_class()`: logits favoring `"NONE"` returns `RecognitionResult(plate=None, ...)`.
- `test_recognize_burst_returns_none_below_threshold()`: uses `metadata.recommended_threshold` when `confidence_threshold=None`, and respects explicit `confidence_threshold` override when provided.
- `test_recognize_burst_rejects_plate_not_in_valid_plates_exact_match()`:
  - Model predicts `"AF894FM"` with 0.99 confidence, `valid_plates={"AF894FG"}` (model/DB drift) → returns `plate=None`.
  - Model predicts `"af894fg"` or `"AF894FH"` when `valid_plates={"AF894FG"}` (case-sensitive / no fuzzy match) → returns `plate=None`.
  - Empty `valid_plates=set()` → returns `plate=None`.
- `test_recognize_burst_handles_empty_burst_and_failing_frames()`: empty frames list or all frames raising in `session.run` returns `RecognitionResult(plate=None, confidence=0.0)` without raising.

- [ ] **Step 2: Run LPR tests to verify they fail**

Run: `python -m pytest tests/test_lpr.py -v`
Expected: FAIL (`RecognitionResult` not defined / old `PlateRecognizer` signature mismatch).

- [ ] **Step 3: Rewrite `src/lpr.py`**

Implement `RecognitionResult` and `PlateRecognizer`:
- Lazy-load `metadata` via `load_metadata(self.metadata_path)` and `onnxruntime.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])` when not injected.
- Effective threshold: `self.confidence_threshold if self.confidence_threshold is not None else metadata.recommended_threshold`.
- Numerically stable softmax (`exp(x - max(x)) / sum(...)`) per frame, average probability vectors across valid frames, pick `argmax`.
- If `best_class == metadata.none_class` or `best_prob < threshold`: return `RecognitionResult(plate=None, confidence=best_prob)`.
- If `best_class not in valid_plates`: log `logger.warning("predicted_plate_not_in_valid_table", plate=best_class, confidence=best_prob)` and return `RecognitionResult(plate=None, confidence=best_prob)`.
- Otherwise return `RecognitionResult(plate=best_class, confidence=best_prob)`.

- [ ] **Step 4: Run LPR tests to verify they pass**

Run: `python -m pytest tests/test_lpr.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -A src/plate_validator.py tests/test_plate_validator.py src/lpr.py tests/test_lpr.py
git commit -m "feat: replace fast-alpr and plate_validator with ONNX PlateRecognizer"
```

---

### Task 5: Service Wiring (`src/service.py`)

**Files:**
- Modify: `src/service.py:17,104-119,177-208`
- Modify: `tests/test_service.py`

**Interfaces:**
- Consumes: `SqlServerRepository(..., plates_table=...)`, `DispatchRepository.get_valid_plates()`, `PlateRecognizer(..., model_path, metadata_path, confidence_threshold)`, `RecognitionResult`, `TruckStateMachine.process_scan(plate, now)`.
- Produces: Updated `TruckTimeService.run_once` and `build_service`.

- [ ] **Step 1: Update `tests/test_service.py` to match new repository, recognizer, and state-machine contracts**

- Replace `PlateValidationResult` imports/instantiations with `RecognitionResult(plate=..., confidence=...)` from `src.lpr`.
- Replace `repo.get_known_plates` mocks/assertions with `repo.get_valid_plates` returning `{"AF894FG"}` / `set()`.
- Update `state_machine.process_scan.assert_called_once_with("AF894FG", now)` (no `is_high_confidence`).
- Update `test_build_service_wires_components_from_settings` to verify `plates_table="custom_plates"`, `model_path="custom/model.onnx"`, `model_metadata_path="custom/model.json"`, `confidence_threshold=0.8`.

- [ ] **Step 2: Run service tests to verify they fail**

Run: `python -m pytest tests/test_service.py -v`
Expected: FAIL (`src/service.py` still calls `get_known_plates`, passes `is_high_confidence`, and uses old `PlateRecognizer` kwargs).

- [ ] **Step 3: Update `src/service.py`**

- In `run_once`: call `valid_plates = self.repo.get_valid_plates()`, `result = self.recognizer.recognize_burst(frames, valid_plates)`, `self.state_machine.process_scan(result.plate, scan_time)`, and log `scan_completed` with `plate=result.plate, confidence=result.confidence`. Keep `_save_debug_image(frames, scan_time, result.plate)` unchanged.
- In `build_service`: pass `plates_table=resolved.plates_table_name` to `SqlServerRepository`, and `model_path=resolved.model_path, metadata_path=resolved.model_metadata_path, confidence_threshold=resolved.model_confidence_threshold` to `PlateRecognizer`.

- [ ] **Step 4: Run full production test suite + linters**

Run: `python -m pytest -v`
Expected: PASS (all production tests pass).

- [ ] **Step 5: Commit**

```bash
git add src/service.py tests/test_service.py
git commit -m "feat: wire ONNX recognizer and patentes table in TruckTimeService"
```

---

### Task 6: Dataset Parser, Training & ONNX Export CLI (`src/dataset.py`, `src/train.py`), `shell.nix` Colab Wrapper & Docs

**Files:**
- Create: `src/dataset.py`
- Create: `src/train.py`
- Modify: `shell.nix`
- Modify: `README.md`
- Create: `tests/test_dataset.py`
- Create: `tests/test_train.py`

**Interfaces:**
- Consumes: `ModelMetadata`, `save_metadata`, `preprocess_frame`, `apply_roi` from `src/model_io.py`.
- Produces:
  - `src/dataset.py`:
    - `NONE_CLASS = "NONE"`
    - `DatasetSample(path: Path, label: str, timestamp: datetime)`
    - `parse_dataset_dir(data_dir: Path, include_plates: Collection[str] | None = None) -> list[DatasetSample]`
    - `split_by_sessions(samples: Sequence[DatasetSample], val_ratio: float = 0.2, session_gap_minutes: int = 30, seed: int = 42) -> tuple[list[DatasetSample], list[DatasetSample]]`
    - `calibrate_threshold(probs: np.ndarray, y_true: np.ndarray, none_index: int, fallback: float = 0.75) -> float`
  - `src/train.py`:
    - `TrainConfig` dataclass + `train_and_export(config: TrainConfig) -> ModelMetadata`
    - `main(argv: Sequence[str] | None = None) -> None` (CLI entrypoint `trucktime-train` / `python -m src.train`)

- [ ] **Step 1: Write failing tests in `tests/test_dataset.py` and `tests/test_train.py`**

In `tests/test_dataset.py` (no PyTorch dependency):
- `test_parse_dataset_dir_parses_plates_none_and_skips_invalid(tmp_path)`: creates `20261217094115-AF894FG.jpg`, `20261217094215.jpg`, `20261217094315-af894fh.png`, `20261217094415-TOOLONG12.jpg`, `notes.txt`, `badname.jpg` → returns 3 valid samples (`AF894FG`, `NONE`, `AF894FH`) and skips the invalid ones.
- `test_parse_dataset_dir_respects_include_plates(tmp_path)`: with `include_plates=["AF894FG"]`, keeps `AF894FG` and `NONE` and skips `AF894FM`.
- `test_split_by_sessions_keeps_temporal_sessions_together()`: 2 sessions per class separated by 2 hours (5 frames each, 1 min apart) → no session spans both `train` and `val`, and every class appears in both `train` and `val`.
- `test_split_by_sessions_falls_back_chronologically_for_single_session()`: 10 consecutive frames 1 min apart for one class → 8 earliest in `train`, 2 latest in `val`.
- `test_calibrate_threshold_selects_high_f1_threshold()`: synthetic probabilities where uncertain wrong predictions sit at 0.55 and correct plate predictions sit at 0.90 → calibrated threshold is between `0.60` and `0.89`.

In `tests/test_train.py` (uses `torch = pytest.importorskip("torch")`):
- `test_train_and_export_smoke_creates_verified_onnx_and_metadata(tmp_path)`: generates 18 tiny synthetic RGB images (6 `NONE`, 6 `AF894FG`, 6 `AF894FH` across 2 sessions each), runs `train_and_export` with `pretrained=False`, `width=64`, `height=36`, `phase1_epochs=1`, `phase2_epochs=1`, `batch_size=4`, and verifies `plate_classifier.onnx` and `plate_classifier.json` exist and load in `PlateRecognizer` to produce valid `RecognitionResult`.

- [ ] **Step 2: Run dataset tests to verify they fail**

Run: `python -m pytest tests/test_dataset.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.dataset'`).

- [ ] **Step 3: Implement `src/dataset.py`**

Implement `NONE_CLASS`, `DatasetSample`, `parse_dataset_dir`, `split_by_sessions`, and `calibrate_threshold`:
- Filename regexes: `^(\d{14})$` → `NONE`, `^(\d{14})-([A-Za-z0-9]{1,7})$` → `plate.upper()`, valid suffixes `{".jpg", ".jpeg", ".png"}` (case-insensitive).
- `split_by_sessions`: sorts each class's samples by `timestamp`, splits into sessions whenever `gap > timedelta(minutes=session_gap_minutes)`, assigns whole sessions to `val` until `~val_ratio` (ensuring at least 1 session in `train` and 1 in `val` when `len(sessions) >= 2`, or chronological 80/20 split when `len(sessions) == 1`).
- `calibrate_threshold`: sweeps candidate thresholds `0.50..0.95` step `0.05`; treats any non-`NONE` prediction below threshold as `NONE`; picks threshold maximizing macro-F1 (tie-breaking toward higher precision / `fallback`).

- [ ] **Step 4: Run dataset tests to verify they pass**

Run: `python -m pytest tests/test_dataset.py -v`
Expected: PASS.

- [ ] **Step 5: Implement `src/train.py`, add `colab` wrapper to `shell.nix`, and update `README.md`**

1. In `src/train.py`:
   - Lazy-import `torch`, `torchvision`, `sklearn.metrics` inside training functions (or module top with clear install hint `uv sync --extra train`).
   - Streaming `PlateImageDataset` reading each image via `cv2.imread` → `apply_roi` → `cv2.resize(..., (width, height), interpolation=cv2.INTER_AREA)` → RGB PIL/Tensor → train augmentations (`ColorJitter`, `RandomAffine(degrees=3, translate=(0.05, 0.05), scale=(0.92, 1.08))`, **no horizontal flip**) → ImageNet normalization.
   - Backbone factory supporting `mobilenet_v3_large` (default), `mobilenet_v3_small`, `resnet18`.
   - Automatic device detection (`cuda` if available else `cpu`), `torch.amp.autocast("cuda")` + `GradScaler` on CUDA, `--grad-accum-steps` support, inverse-frequency class weights in `CrossEntropyLoss`, 2-phase training (Phase 1 frozen head, Phase 2 unfreeze with lower LR + early stopping on val macro-F1).
   - Export best checkpoint to `plate_classifier.onnx`, verify numerical parity against `onnxruntime.InferenceSession` on a sample tensor, save `plate_classifier.json` with calibrated `recommended_threshold` and metrics, and print accuracy, macro-F1, per-class report, and confusion matrix.
   - CLI flags: `--data-dir`, `--output-dir`, `--arch`, `--width`, `--height`, `--roi` (`x1,y1,x2,y2`), `--plates`, `--phase1-epochs`, `--phase2-epochs`, `--batch-size`, `--grad-accum-steps`, `--val-ratio`, `--session-gap-minutes`, `--no-pretrained`.
2. In `shell.nix`, add `(pkgs.writeShellScriptBin "colab" ''exec ${pkgs.uv}/bin/uvx --from google-colab-cli colab "$@"'')` to `packages`.
3. Update `README.md` to document the new ONNX classifier architecture, `dbo.patentes` schema (`001_init.sql` and `002_patentes.sql`), updated `.env` variables, and local + `google-colab-cli` training/deployment workflow.

- [ ] **Step 6: Run full test suite, linter, formatter check, and type checker**

Run:
```bash
python -m pytest -v
ruff check .
ruff format --check .
ty check
```
Expected: All tests pass (or `test_train.py` skipped cleanly if `torch` is not installed in the dev venv), `ruff check`, `ruff format --check`, and `ty check` exit 0.

- [ ] **Step 7: Commit**

```bash
git add src/dataset.py src/train.py shell.nix README.md tests/test_dataset.py tests/test_train.py
git commit -m "feat: add custom NN training pipeline, colab CLI wrapper, and docs"
```
