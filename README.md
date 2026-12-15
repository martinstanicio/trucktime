# TruckTime

CPU-only Python service for monitoring an IP camera (RTSP) in a dispatch bay, reading Argentine trailer license plates (`AA000AA` and `AAA000`, automatically stripping the `101` trailer prefix), and recording truck arrival, departure, and confirmation times in **Microsoft SQL Server 2023**.

## Features

- **Periodic full-frame scanning:** Captures a short burst of frames every `SCAN_INTERVAL_SECONDS` (default `60` s) without ROI cropping.
- **CPU-only ONNX LPR:** Uses `fast-alpr` / `fast-plate-ocr` on CPU (`CPUExecutionProvider`) with CLAHE contrast enhancement and burst consensus.
- **Argentine plate normalization & self-improvement:** Strips `101` trailer prefixes, corrects positional OCR confusions, and fuzzy-matches medium-confidence reads against `patentes_conocidas` (built automatically from high-confidence reads, without storing images).
- **15-minute grace window:** Marks `hora_salida` (`confirmacion = 0`) when the active plate disappears, reverts it if the same plate returns within `CONFIRMATION_SECONDS` (default `900` s) with no other plate in between, and confirms (`confirmacion = 1`) once the window expires or another truck arrives.
- **Resilient RTSP & SQL handling:** Detects frozen streams, backs off on camera outages without marking false exits, and resets broken ODBC connections automatically.

---

## Prerequisites

- **OS:** Windows (Windows Server / Windows 10/11)
- **Python:** Python 3.11+ (used to bootstrap `uv`, which manages Python 3.12 automatically)
- **Database:** Microsoft SQL Server 2023 (or SQL Server Express)
- **ODBC Driver:** **Microsoft ODBC Driver 18 for SQL Server** (runtime only; SDK is not required)

---

## Setup from Scratch

### 1. Install `uv` and project dependencies

```powershell
python -m pip install uv
python -m uv sync
```

### 2. Install Microsoft ODBC Driver 18 for SQL Server

```powershell
winget install Microsoft.msodbcsql.18
```

### 3. Initialize the SQL Server database

Run [sql/001_init.sql](sql/001_init.sql) in SSMS or `sqlcmd` with an account that has permission to create databases (or select an existing `trucktime` database and run the table/index statements):

- `dbo.despachos_camiones`: `ID`, `patente`, `hora_llegada`, `hora_salida`, `confirmacion`
- `dbo.patentes_conocidas`: `patente`, `total_visitas`, `ultima_vez_vista`

If running as a Windows Service or using SQL authentication, enable **SQL Server and Windows Authentication mode** in SSMS and create a SQL login with `db_datareader` and `db_datawriter` on `trucktime`. For SQL Server Express, also enable **TCP/IP** in **SQL Server Configuration Manager → Protocols for SQLEXPRESS** and restart the service.

### 4. Configure `.env`

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Set `RTSP_URL` and `SQL_CONNECTION_STR`:

```env
# Camera RTSP URL (URL-encode special characters like @ or # in the password)
RTSP_URL=rtsp://user:password@192.168.1.100:554/stream1

# SQL Server (Windows Authentication, default instance)
SQL_CONNECTION_STR=Driver={ODBC Driver 18 for SQL Server};Server=localhost;Database=trucktime;Trusted_Connection=yes;TrustServerCertificate=yes;

# SQL Server Express (SQL Authentication example)
# SQL_CONNECTION_STR=Driver={ODBC Driver 18 for SQL Server};Server=localhost\SQLEXPRESS;Database=trucktime;Uid=trucktime_app;Pwd=YOUR_PASSWORD;Encrypt=yes;TrustServerCertificate=yes;
```

All timing and recognition thresholds in `.env` are configurable with defaults:

| Variable | Default | Description |
| --- | --- | --- |
| `SCAN_INTERVAL_SECONDS` | `60` | Seconds between scan cycles |
| `CONFIRMATION_SECONDS` | `900` | Grace window (seconds) before confirming `hora_salida` |
| `FRAMES_PER_SCAN` | `3` | Frames captured per scan burst |
| `FRAME_CAPTURE_INTERVAL_MS` | `300` | Delay between frames in a burst (ms) |
| `OCR_HIGH_CONFIDENCE` | `0.85` | Minimum confidence for direct acceptance & catalog updates |
| `OCR_MEDIUM_CONFIDENCE` | `0.55` | Minimum confidence to attempt fuzzy matching |
| `MAX_FUZZY_DISTANCE` | `1` | Maximum weighted edit distance for fuzzy matches |
| `DETECTOR_MODEL` | `yolo-v9-s-608-license-plate-end2end` | ONNX license plate detector model (`fast-alpr`) |
| `RTSP_RETRY_DELAY_SECONDS` | `5` | Initial RTSP reconnect backoff (seconds) |
| `RTSP_MAX_RETRY_DELAY_SECONDS` | `60` | Maximum RTSP reconnect backoff (seconds) |
| `LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`); `DEBUG` also saves processed frames |
| `DEBUG_IMAGES_DIR` | `out` | Folder where processed frames are saved (`YYYYMMDDHHMMSS[-PATENTE].jpg`) when `LOG_LEVEL=DEBUG` |

---

## Running TruckTime

```powershell
python -m src
```

Or via `uv`:

```powershell
uv run trucktime
```

Press `Ctrl+C` to stop the service gracefully.

*(Note: On first run with a real camera, `fast-alpr` downloads its CPU ONNX models automatically.)*

---

## Development & Verification

```powershell
python -m pytest -v
ruff check .
ruff format --check .
ty check
```

## Project Structure

```text
├── sql/
│   └── 001_init.sql          # SQL Server 2023 tables and indexes
├── src/
│   ├── __main__.py           # CLI entrypoint & signal handling
│   ├── camera.py             # Resilient RTSP burst capture & freeze detection
│   ├── config.py             # Typed .env settings (pydantic-settings)
│   ├── lpr.py                # CPU-only ONNX plate detector/OCR & burst consensus
│   ├── plate_validator.py    # Argentine plate validation, 101 stripping & fuzzy match
│   ├── repository.py         # SQL Server 2023 repository (pyodbc)
│   ├── service.py            # Main polling loop & logging setup
│   └── state_machine.py      # Arrival, provisional exit & 15-min grace logic
├── tests/                    # Unit test suite (pytest)
├── .env.example              # Environment variable template
└── pyproject.toml            # uv, pytest, ruff, and ty configuration
```
