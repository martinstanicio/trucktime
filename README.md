# TruckTime

Servicio en Python (100% CPU en producción) para monitorear una cámara IP (RTSP) en la zona de despacho, clasificar patentes mediante una **red neuronal entrenada específicamente con imágenes de esa cámara** (exportada a ONNX) y registrar horarios de llegada, salida y confirmación en **Microsoft SQL Server 2023**.

## Características principales

- **Red neuronal entrenada a medida (ONNX en CPU):** reemplaza detectores genéricos y OCR por un clasificador CNN entrenado directamente sobre imágenes de la cámara real (`plate_classifier.onnx` + `plate_classifier.json`), con soporte de resolución alta y recorte ROI opcional sobre el 4K original.
- **Validación estricta por lista cerrada (`dbo.patentes`):** toda predicción se valida por **match exacto** contra la tabla `dbo.patentes (patente VARCHAR(7))`. Si una patente no está en esa tabla o no supera el umbral de confianza, no se registra.
- **Consenso por ráfaga:** captura una ráfaga breve de frames cada `SCAN_INTERVAL_SECONDS` (por defecto `60` s) y promedia las probabilidades *softmax* de la ráfaga.
- **Ventana de gracia de 15 minutos:** marca `hora_salida` (`confirmacion = 0`) apenas deja de verse la patente activa; la revierte (`hora_salida = NULL`) si reaparece dentro de `CONFIRMATION_SECONDS` (por defecto `900` s) sin que haya ingresado otra patente en el medio; y confirma la salida (`confirmacion = 1`) al vencer el plazo o al ingresar otro camión.
- **Resiliencia en producción:** detecta streams RTSP congelados, aplica *backoff* ante caídas de cámara sin generar falsas salidas y verifica/reconecta automáticamente conexiones ODBC cerradas por inactividad (`08S01`).

---

## Requisitos previos

- **Sistema operativo (producción):** Windows (Windows Server / Windows 10/11)
- **Python:** Python 3.11–3.12 (gestionado automáticamente con `uv`)
- **Base de datos:** Microsoft SQL Server 2023 (o SQL Server Express)
- **Driver ODBC:** **Microsoft ODBC Driver 18 for SQL Server**

---

## Instalación en producción

### 1. Instalar `uv` y las dependencias de producción (sin PyTorch)

```powershell
python -m pip install uv
python -m uv sync --no-dev
```

*(Omití `--no-dev` si también querés instalar `pytest`, `ruff` y `ty`.)*

### 2. Instalar Microsoft ODBC Driver 18 for SQL Server

```powershell
winget install Microsoft.msodbcsql.18
```

### 3. Inicializar o migrar la base de datos en SQL Server

- **Instalación nueva:** ejecutá [sql/001_init.sql](sql/001_init.sql) en SSMS o `sqlcmd`.
- **Base existente:** ejecutá [sql/002_patentes.sql](sql/002_patentes.sql) para crear `dbo.patentes` sin tocar datos previos.

Luego cargá las patentes válidas de la flota en `dbo.patentes`:

```sql
INSERT INTO dbo.patentes (patente) VALUES
    ('AF894FG'),
    ('AF894FH'),
    ('AF894FI'),
    ('AF894FJ'),
    ('AF894FM');
```

### 4. Copiar el modelo entrenado

Copiá los dos archivos generados por el entrenamiento (`plate_classifier.onnx` y `plate_classifier.json`) a la carpeta `models/` del servidor de producción.

### 5. Configurar `.env`

Copiá [.env.example](.env.example) a `.env` y configurá `RTSP_URL` y `SQL_CONNECTION_STR`:

| Variable | Default | Descripción |
| --- | --- | --- |
| `RTSP_URL` | *(requerida)* | URL RTSP de la cámara |
| `SQL_CONNECTION_STR` | *(requerida)* | Cadena de conexión ODBC a SQL Server |
| `DISPATCH_TABLE_NAME` | `despachos_camiones` | Tabla de estadías de despacho |
| `PLATES_TABLE_NAME` | `patentes` | Tabla de patentes válidas (match exacto) |
| `SCAN_INTERVAL_SECONDS` | `60` | Segundos entre ciclos de escaneo |
| `CONFIRMATION_SECONDS` | `900` | Tiempo de gracia (segundos) antes de confirmar `hora_salida` |
| `FRAMES_PER_SCAN` | `3` | Cantidad de frames capturados por ráfaga |
| `FRAME_CAPTURE_INTERVAL_MS` | `300` | Pausa entre frames de una misma ráfaga (ms) |
| `MODEL_PATH` | `models/plate_classifier.onnx` | Ruta al modelo ONNX exportado |
| `MODEL_METADATA_PATH` | `models/plate_classifier.json` | Ruta a la metadata del modelo |
| `MODEL_CONFIDENCE_THRESHOLD` | *(opcional)* | Sobreescribe `recommended_threshold` de `MODEL_METADATA_PATH` |
| `RTSP_RETRY_DELAY_SECONDS` | `5` | Espera inicial de reconexión RTSP (segundos) |
| `RTSP_MAX_RETRY_DELAY_SECONDS` | `60` | Espera máxima de reconexión RTSP (segundos) |
| `LOG_LEVEL` | `INFO` | Nivel de log (`DEBUG` guarda frames en `DEBUG_IMAGES_DIR`) |
| `DEBUG_IMAGES_DIR` | `out` | Carpeta de capturas `YYYYMMDDHHMMSS[-PATENTE].jpg` en modo `DEBUG` |

---

## Entrenamiento del modelo

El dataset debe ser una carpeta plana con imágenes `.jpg`/`.jpeg`/`.png` etiquetadas en el nombre del archivo (mismo formato que genera `LOG_LEVEL=DEBUG`):

- `YYYYMMDDHHMMSS-<PATENTE>.jpg` → ejemplo: `20261217094115-AF894FG.jpg`
- `YYYYMMDDHHMMSS.jpg` → sin patente reconocible (clase `NONE`)

### Opción A: En Google Colab GPU desde la terminal (`google-colab-cli`)

En NixOS/WSL con `nix-shell`, el comando `colab` ya viene incluido en [shell.nix](shell.nix) (en otros entornos instalalo con `uv tool install google-colab-cli`).

```bash
# 1. Autenticar (una sola vez) y crear una sesión con GPU T4
colab auth
colab new -s trucktime --gpu T4

# 2. Subir el dataset comprimido (o montar Drive con: colab drivemount -s trucktime)
colab upload -s trucktime dataset.zip /content/dataset.zip

# 3. Abrir consola remota para instalar y entrenar
colab console -s trucktime
```

Dentro de la sesión remota de Colab:

```bash
git clone <URL_DEL_REPO> /content/trucktime
cd /content/trucktime
unzip -q /content/dataset.zip -d /content/dataset
pip install -q -e ".[train]"
python -m src.train \
  --data-dir /content/dataset \
  --width 1280 --height 720 \
  --output-dir /content/models
```

*(Opcional: pasá `--roi x1,y1,x2,y2` normalizado entre `0` y `1` para recortar la franja de la patente sobre el 4K nativo antes de redimensionar, o `--plates AF894FG,AF894FH,...` para excluir patentes dadas de baja.)*

Al finalizar, descargá el paquete entrenado y apagá la instancia:

```bash
colab download -s trucktime /content/models/plate_classifier.onnx ./models/plate_classifier.onnx
colab download -s trucktime /content/models/plate_classifier.json ./models/plate_classifier.json
colab stop -s trucktime
```

### Opción B: Entrenamiento local (CPU o GPU propia)

```bash
uv sync --extra train
python -m src.train --data-dir ./dataset --width 640 --height 360 --output-dir ./models
```

Al dar de alta o de baja un camión en la flota: actualizá `dbo.patentes`, sumá o quitá las imágenes correspondientes en el dataset, reentrená y copiá los nuevos `plate_classifier.onnx` y `plate_classifier.json` al servidor de producción.

---

## Estructura de la Base de Datos

```mermaid
erDiagram
    despachos_camiones {
        BIGINT ID PK "IDENTITY(1,1)"
        VARCHAR(7) patente "Patente validada contra dbo.patentes"
        DATETIME2(0) hora_llegada "Inicio de estadía"
        DATETIME2(0) hora_salida "NULL si sigue en planta"
        BIT confirmacion "0 = abierta/provisoria, 1 = confirmada"
    }

    patentes {
        VARCHAR(7) patente PK "Lista cerrada de patentes válidas (match exacto)"
    }
```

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

---

## Desarrollo y verificación

```bash
python -m pytest -v
ruff check .
ruff format --check .
ty check
```
