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

### 3. Inicializar la base de datos en SQL Server

Ejecutá [sql/init.sql](sql/init.sql) en SSMS o `sqlcmd`.

Luego cargá las patentes válidas de la flota en `dbo.patentes`:

```sql
INSERT INTO dbo.patentes (patente) VALUES
    ('AF894FG'),
    ('AF894FH'),
    ('AF894FI'),
    ('AF894FJ'),
    ('AF894FM');
```

### 4. Descargar el modelo entrenado

Los modelos se publican como **GitHub Releases** del repositorio, incluyen `plate_classifier.onnx` y `plate_classifier.json`.

Descargá ambos archivos desde la sección de [Releases](https://github.com/martinstanicio/trucktime/releases) (ya sea desde el navegador o desde la línea de comandos) y guardalos dentro de la carpeta `models/`:

```powershell
curl -L -o models/plate_classifier.onnx https://github.com/martinstanicio/trucktime/releases/latest/download/plate_classifier.onnx
curl -L -o models/plate_classifier.json https://github.com/martinstanicio/trucktime/releases/latest/download/plate_classifier.json
```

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
| `LOG_FILE` | *(opcional)* | Archivo de log con rotación diaria a medianoche (ej. `logs/trucktime.log`) |
| `LOG_RETENTION_DAYS` | `14` | Cantidad de días de logs rotados a conservar |
| `DEBUG_IMAGES_DIR` | `out` | Carpeta de capturas `YYYYMMDDHHMMSS[-PATENTE].jpg` en modo `DEBUG` |
| `DASHBOARD_HOST` | `127.0.0.1` | Host donde escucha el dashboard Andon (`0.0.0.0` para acceso LAN) |
| `DASHBOARD_PORT` | `11720` | Puerto HTTP del dashboard Andon |
| `DASHBOARD_POLL_SECONDS` | `10` | Intervalo de actualización automática del tablero (segundos) |
| `CONFIG_TABLE_NAME` | `config` | Tabla de configuración de umbrales del semáforo |

---

## Entrenamiento del modelo

El dataset debe ser una carpeta plana (por ejemplo `out/`) con imágenes `.jpg`/`.jpeg`/`.png` etiquetadas en el nombre del archivo (mismo formato que genera `LOG_LEVEL=DEBUG`):

- `YYYYMMDDHHMMSS-<PATENTE>.jpg` → ejemplo: `20261217094115-AF894FG.jpg`
- `YYYYMMDDHHMMSS.jpg` → sin patente reconocible (clase `NONE`)

> [!tip]
> Se recomienda utilizar el recorte de la mitad superior, ya que en la cámara del canopi la patente siempre aparece en la mitad superior (tanto de cerca como de lejos), mientras que la mitad inferior muestra solo las franjas del paragolpes y el piso. Usar `--roi 0.0,0.0,1.0,0.5 --width 1280 --height 360` conserva la proporción exacta (32:9), elimina el fondo irrelevante y acelera tanto el entrenamiento como la inferencia en CPU. El ROI queda guardado en `plate_classifier.json` y producción lo aplica automáticamente.

### Opción A: En Google Colab GPU desde la terminal (`google-colab-cli`)

Instalá el CLI de Google Colab con `uv`:

```bash
uv tool install google-colab-cli
```

#### 1. Preparar la sesión y subir `dataset.zip` a Google Drive

1. Comprimí las imágenes de entrenamiento en un archivo `dataset.zip` y subilo a Google Drive.
2. En Google Drive, hacé clic derecho sobre `dataset.zip` → **Compartir** → **Cualquier persona con el enlace** y copiá el `<FILE_ID>` de la URL (`https://drive.google.com/file/d/<FILE_ID>/view`).
3. Desde tu terminal, autenticá Colab y creá una instancia con GPU T4:

```bash
colab auth
colab new -s trucktime --gpu T4
```

#### 2. Entrenar dentro de la sesión remota (`colab ssh`)

Conectate a la instancia remota:

```bash
colab ssh -s trucktime
```

Descargar y descomprimir dataset.zip desde Google Drive en disco local rápido (/content/):

```bash
pip install -q gdown
gdown --id <FILE_ID> -O /content/dataset.zip
mkdir -p /content/dataset
unzip -q /content/dataset.zip -d /content/dataset
```

Clonar el repo e instalar dependencias (Colab ya trae PyTorch + CUDA preinstalados, así que solo se instalan las dependencias livianas faltantes):

```bash
git clone -b dev https://github.com/martinstanicio/trucktime.git /content/trucktime
cd /content/trucktime
pip install -q onnx onnxruntime structlog pydantic-settings
```

Entrenar (recortando la mitad inferior de la imagen) y exportar ONNX + JSON:

```bash
python -m src.train \
  --data-dir /content/dataset \
  --roi 0.0,0.0,1.0,0.5 \
  --width 1280 --height 360 \
  --batch-size 16 \
  --output-dir /content/models
```

*(Una vez descargado `dataset.zip` en Colab, ya podés volver el archivo en Google Drive a **Restringido**.)*

> [!note]
> Pasá `--plates AF894FG,AF894FH,...` para excluir del entrenamiento patentes dadas de baja sin borrar sus fotos, o `--batch-size 8 --grad-accum-steps 2` si usás resoluciones más altas con poca VRAM.

Al terminar, salí de la sesión con `exit`.

#### 3. Descargar el modelo a tu PC y apagar Colab

```bash
mkdir -p models
colab download -s trucktime /content/models/plate_classifier.onnx ./models/plate_classifier.onnx
colab download -s trucktime /content/models/plate_classifier.json ./models/plate_classifier.json
colab stop -s trucktime
```

### Opción B: Entrenamiento local (CPU o GPU propia)

```bash
uv sync --extra train
python -m src.train \
  --data-dir ./out \
  --roi 0.0,0.0,1.0,0.5 \
  --width 960 --height 270 \
  --output-dir ./models
```

Al dar de alta o de baja un camión en la flota: actualizá `dbo.patentes`, sumá o quitá las imágenes correspondientes en el dataset, reentrená, subí los nuevos `plate_classifier.onnx` y `plate_classifier.json` como una nueva **Release** en GitHub y descargalos en `models/` del servidor de producción.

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

Al iniciar, levanta simultáneamente el servicio de escaneo y el **Dashboard Andon**:

- Tablero principal: `http://127.0.0.1:11720/`
- Configuración (patentes y umbrales): `http://127.0.0.1:11720/config`

Presioná `Ctrl+C` para detener el servicio y el dashboard de forma ordenada.

---

## Desarrollo y verificación

```bash
python -m pytest -v
ruff check .
ruff format --check .
ty check
```
