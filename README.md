# TruckTime

Servicio en Python (100% CPU) para monitorear una cámara IP (RTSP) en la zona de despacho, leer patentes argentinas de acoplados (`AA000AA` y `AAA000`, eliminando automáticamente el prefijo `101`) y registrar los horarios de llegada, salida y confirmación de camiones en **Microsoft SQL Server 2023**.

## Características principales

- **Escaneo periódico sobre imagen completa:** captura una ráfaga breve de frames cada `SCAN_INTERVAL_SECONDS` (por defecto `60` s) sin recorte por zona de interés (ROI).
- **LPR ONNX en CPU:** utiliza `fast-alpr` / `fast-plate-ocr` en CPU (`CPUExecutionProvider`) con preprocesamiento CLAHE, cascada automática de fallback (gamma, brillo y contraste) para iluminación difícil y consenso por ráfaga.
- **Validación argentina y automejora:** elimina el prefijo `101` de acoplados, corrige confusiones OCR por posición y aplica *fuzzy matching* en lecturas de confianza media contra `patentes_conocidas` (catálogo de texto que se construye automáticamente con lecturas de alta confianza, sin almacenar imágenes).
- **Ventana de gracia de 15 minutos:** marca `hora_salida` (`confirmacion = 0`) apenas deja de verse la patente activa; la revierte (`hora_salida = NULL`) si reaparece dentro de `CONFIRMATION_SECONDS` (por defecto `900` s) sin que haya ingresado otra patente en el medio; y confirma la salida (`confirmacion = 1`) al vencer el plazo o al ingresar otro camión.
- **Resiliencia en producción:** detecta streams RTSP congelados, aplica *backoff* ante caídas de cámara sin generar falsas salidas y verifica/reconecta automáticamente conexiones ODBC cerradas por inactividad (`08S01`).

---

## Requisitos previos

- **Sistema operativo:** Windows (Windows Server / Windows 10/11)
- **Python:** Python 3.11+ (para instalar `uv`, que gestiona Python 3.12 automáticamente)
- **Base de datos:** Microsoft SQL Server 2023 (o SQL Server Express)
- **Driver ODBC:** **Microsoft ODBC Driver 18 for SQL Server** (solo runtime; no se requiere el SDK)

---

## Instalación desde cero

### 1. Instalar `uv` y las dependencias del proyecto

```powershell
python -m pip install uv
python -m uv sync --no-dev
```

*(Omití `--no-dev` si también querés instalar `pytest`, `ruff` y `ty`.)*

### 2. Instalar Microsoft ODBC Driver 18 for SQL Server

```powershell
winget install Microsoft.msodbcsql.18
```

### 3. Inicializar la base de datos en SQL Server

Ejecutá [sql/001_init.sql](sql/001_init.sql) en SSMS o `sqlcmd` con un usuario que tenga permisos para crear bases de datos (o seleccioná una base `trucktime` ya creada y ejecutá únicamente la creación de tablas e índices).

Si vas a correr el servicio con autenticación SQL (por ejemplo como servicio de Windows), habilitá **SQL Server and Windows Authentication mode** en SSMS y creá un login con roles `db_datareader` y `db_datawriter` sobre `trucktime`. En **SQL Server Express**, recordá también habilitar **TCP/IP** en **SQL Server Configuration Manager → Protocols for SQLEXPRESS** y reiniciar el servicio.

### 4. Configurar `.env`

Copiá [.env.example](.env.example) a `.env`:

```powershell
Copy-Item .env.example .env
```

Configurá `RTSP_URL` y `SQL_CONNECTION_STR`:

```env
# URL RTSP de la cámara (codificar en formato URL caracteres especiales como @ o # en la clave)
RTSP_URL=rtsp://usuario:clave@192.168.1.100:554/stream1

# SQL Server (Autenticación de Windows, instancia por defecto)
SQL_CONNECTION_STR=Driver={ODBC Driver 18 for SQL Server};Server=localhost;Database=trucktime;Trusted_Connection=yes;TrustServerCertificate=yes;

# SQL Server Express (ejemplo con Autenticación SQL)
# SQL_CONNECTION_STR=Driver={ODBC Driver 18 for SQL Server};Server=localhost\SQLEXPRESS;Database=trucktime;Uid=trucktime_app;Pwd=TU_CLAVE;Encrypt=yes;TrustServerCertificate=yes;
```

Todos los parámetros de tiempo, umbrales y diagnóstico son configurables vía `.env`:

| Variable | Default | Descripción |
| --- | --- | --- |
| `SCAN_INTERVAL_SECONDS` | `60` | Segundos entre ciclos de escaneo |
| `CONFIRMATION_SECONDS` | `900` | Tiempo de gracia (segundos) antes de confirmar `hora_salida` |
| `FRAMES_PER_SCAN` | `3` | Cantidad de frames capturados por ráfaga |
| `FRAME_CAPTURE_INTERVAL_MS` | `300` | Pausa entre frames de una misma ráfaga (ms) |
| `OCR_HIGH_CONFIDENCE` | `0.85` | Confianza mínima para aceptación directa y alta en `patentes_conocidas` |
| `OCR_MEDIUM_CONFIDENCE` | `0.55` | Confianza mínima para intentar *fuzzy matching* |
| `MAX_FUZZY_DISTANCE` | `1` | Distancia de edición ponderada máxima para *fuzzy matching* |
| `DETECTOR_MODEL` | `yolo-v9-s-608-license-plate-end2end` | Modelo detector ONNX de patentes (`fast-alpr`) |
| `RTSP_RETRY_DELAY_SECONDS` | `5` | Espera inicial de reconexión RTSP (segundos) |
| `RTSP_MAX_RETRY_DELAY_SECONDS` | `60` | Espera máxima de reconexión RTSP (segundos) |
| `LOG_LEVEL` | `INFO` | Nivel de log (`DEBUG`, `INFO`, `WARNING`, `ERROR`); `DEBUG` además guarda los frames procesados |
| `DEBUG_IMAGES_DIR` | `out` | Carpeta donde se guardan las imágenes (`YYYYMMDDHHMMSS[-PATENTE].jpg`) en modo `DEBUG` |

---

## Estructura de la Base de Datos

El esquema definido en [sql/001_init.sql](sql/001_init.sql) consta de dos tablas independientes:

```mermaid
erDiagram
    despachos_camiones {
        BIGINT ID PK "IDENTITY(1,1)"
        VARCHAR(7) patente "Formato AA000AA o AAA000"
        DATETIME2(0) hora_llegada "Inicio de estadía"
        DATETIME2(0) hora_salida "NULL si sigue en planta"
        BIT confirmacion "0 = abierta/provisoria, 1 = confirmada"
    }

    patentes_conocidas {
        VARCHAR(7) patente PK "Patente normalizada"
        INT total_visitas "Cantidad de lecturas de alta confianza"
        DATETIME2(0) ultima_vez_vista "Último registro de alta confianza"
    }
```

### Detalle de tablas e índices

- **`dbo.despachos_camiones`** *(tabla principal y contrato con los sistemas de soporte)*:
  - `ID`: identificador autoincremental único de la estadía.
  - `patente`: patente argentina normalizada en mayúsculas sin espacios ni prefijo `101`.
  - `hora_llegada`: fecha y hora en que se detectó el ingreso del camión.
  - `hora_salida`: fecha y hora en que dejó de verse la patente (`NULL` mientras el camión sigue en posición de carga).
  - `confirmacion`:
    - `0`: estadía en curso, o salida provisoria dentro de `CONFIRMATION_SECONDS` (puede revertirse si fue una obstrucción temporal).
    - `1`: salida confirmada (venció la ventana de gracia o ingresó otro camión distinto). Los sistemas de soporte deben consultar las filas con `confirmacion = 1` para marcar un lote como despachado.
  - **Índices:** `IX_despachos_confirmacion_salida (confirmacion, hora_salida, patente)` y `IX_despachos_patente_llegada (patente, hora_llegada DESC)`.

- **`dbo.patentes_conocidas`** *(catálogo auxiliar de automejora)*:
  - Arranca vacía y se alimenta únicamente cuando una patente se lee con confianza alta (`>= OCR_HIGH_CONFIDENCE`), evitando contaminar el historial con lecturas dudosas.
  - Se utiliza para resolver lecturas de confianza media mediante *fuzzy matching*.

---

## Ejecución

```powershell
python -m src
```

O usando `uv`:

```powershell
python -m uv run trucktime
```

Presioná `Ctrl+C` para detener el servicio de forma ordenada.

*(Nota: en el primer arranque con cámara real, `fast-alpr` descarga automáticamente los pesos ONNX del detector y del OCR).*

---

## Desarrollo y verificación

```powershell
python -m pytest -v
ruff check .
ruff format --check .
ty check
```

## Estructura del proyecto

```text
├── sql/
│   └── 001_init.sql          # Tablas e índices para SQL Server 2023
├── src/
│   ├── __main__.py           # Punto de entrada CLI y manejo de señales
│   ├── camera.py             # Captura RTSP en ráfaga y detección de stream congelado
│   ├── config.py             # Configuración tipada desde .env (pydantic-settings)
│   ├── lpr.py                # Detector/OCR ONNX en CPU, fallback de iluminación y consenso
│   ├── plate_validator.py    # Validación argentina, limpieza de 101 y fuzzy matching
│   ├── repository.py         # Repositorio SQL Server 2023 (pyodbc)
│   ├── service.py            # Bucle principal, logs e exportación en modo DEBUG
│   └── state_machine.py      # Máquina de estados de llegada, salida y gracia de 15 min
├── tests/                    # Suite de tests unitarios (pytest)
├── .env.example              # Plantilla de variables de entorno
└── pyproject.toml            # Configuración de uv, pytest, ruff y ty
```
