# Diseño del Sistema: TruckTime (Monitoreo de Patentes en Zona de Despacho)

**Fecha:** 2026-12-11  
**Estado:** Listo para aprobación  

## 1. Propósito y Alcance

**TruckTime** es un servicio para línea de producción que monitorea de forma periódica una cámara IP fija en la zona de despacho, lee la patente del camión en posición de carga y registra su hora de llegada, hora de salida y estado de confirmación en **Microsoft SQL Server 2023**.

El sistema cumple dos objetivos:

1. Generar datos para calcular estadísticas de tiempos de despacho.
2. Permitir que los sistemas de soporte consulten la tabla periódicamente para marcar lotes de producción como despachados (y corregir/descartar salidas provisorias mediante la columna de confirmación).

### Alcance (In-Scope)

- Ingesta periódica del stream RTSP de la cámara IP (cada `SCAN_INTERVAL_SECONDS`, por defecto `60` s).
- Detección y lectura (LPR/ANPR) de patentes argentinas en la parte trasera (lado acompañante) del acoplado sobre **toda la imagen**, eliminando el prefijo `101` cuando aparezca y normalizando al formato `AA000AA` o `AAA000`.
- Registro de llegada, salida provisoria, reversión ante obstrucción temporal dentro de `CONFIRMATION_SECONDS` (por defecto `900` s = 15 min) y confirmación final.
- Automejora de lecturas de baja confianza mediante comparación contra el catálogo de patentes conocidas que el sistema va construyendo por sí mismo.

### Fuera de Alcance (Non-Goals)

- Control físico de barreras, semáforos o balanzas.
- Lógica de negocio de lotes u órdenes de carga (los sistemas de soporte leen la tabla de TruckTime).
- Reconocimiento de múltiples dársenas simultáneas en una misma cámara.
- Interfaz web de administración compleja (basta con logs estructurados y los datos en SQL Server).
- Almacenamiento de imágenes o calibración previa con datasets externos: el sistema arranca sin información previa y genera su propio catálogo de patentes (solo texto) a medida que opera.
- Aceleración por GPU (ejecución simple 100% en CPU).

### Anti-Goals (Qué haría fallar al sistema aunque técnicamente funcione)

- **Falsas salidas por oclusión:** cerrar definitivamente una estadía cuando un operario o autoelevador tapa la patente unos minutos.
- **Despachos prematuros en sistemas de soporte:** que soporte marque un lote como despachado antes de que `confirmacion = 1`.
- **Falsos ingresos por tráfico de paso:** registrar un camión que cruza por el fondo o un texto ajeno como si hubiera ingresado a cargar.
- **Envenenamiento del historial:** guardar lecturas dudosas en el catálogo de automejora y propagar errores a futuras lecturas.

---

## 2. Enfoques Evaluados y Decisión

Se evaluaron tres alternativas:

1. **Servicio Python modular con `uv` (OpenCV + detector ONNX de patentes + OCR especializado en CPU + `pyodbc`)** — *Elegida*.
2. **Worker Service en .NET 8 (C#) + ONNX Runtime** — Descartada por menor madurez y mayor costo de desarrollo en el ecosistema de visión por computadora.
3. **Motor LPR comercial / analítica embebida en cámara + integrador** — Descartada por costos de licencia recurrentes y menor control sobre el OCR crudo para la automejora.

**Decisión:** Opción 1, ejecutada directamente sobre **Windows Server** **sin Docker**, **100% en CPU** (sin GPU), gestionada con **`uv`** (con acceso a internet para instalar dependencias y descargar modelos ONNX) y registrada como servicio nativo de Windows (vía WinSW o NSSM).

---

## 3. Stack Tecnológico

| Componente | Tecnología elegida | Motivo |
| --- | --- | --- |
| Lenguaje y gestor | **Python 3.11 / 3.12 + `uv`** | Entorno reproducible con `uv sync` / `uv run`, sin contenedores, arranque rápido. |
| Ingesta de video | **OpenCV (`opencv-python-headless`)** sobre RTSP | Estándar simple y estable para capturar frames de cámaras IP. |
| Detección de patente | **Detector ONNX preentrenado en CPU** (`onnxruntime` + modelo liviano como `yolo-v9-t-384-license-plate-end2end`) | Ejecución simple en CPU sin GPU ni entrenamiento previo; detecta la patente en toda la imagen. |
| OCR de patente | **`fast-plate-ocr` (ONNX en CPU)** | Liviano, rápido en CPU y específico para patentes, sin requerir GPU. |
| Base de datos | **Microsoft SQL Server 2023** | Requerimiento del proyecto e interfaz directa con los sistemas de soporte. |
| Driver BD | **`pyodbc`** + **ODBC Driver 18 for SQL Server** | Driver oficial de Microsoft con soporte nativo en Windows. |
| Configuración y logs | **`pydantic-settings`** + **`structlog`** | Configuración tipada vía `.env` con defaults para todos los números y logs rotativos. |

---

## 4. Arquitectura y Flujo de Datos

```text
[Cámara IP (RTSP) - Trasera lado acompañante]
       │
       ▼ (Cada SCAN_INTERVAL_SECONDS = 60s, ráfaga de FRAMES_PER_SCAN)
[Captura resiliente (imagen completa)]
       │
       ▼
[Detector ONNX de Patente (CPU)] ──► ¿Hay patente en la imagen?
       │                                    │
       │ Sí                                 │ No
       ▼                                    ▼
[Preprocesamiento + OCR (CPU)]       [Máquina de Estados: escaneo sin patente]
       │
       ▼
[Strip prefijo "101" + Validador AR + Fuzzy Match]
       │
       ▼
[Máquina de Estados de Estadía] ──► [SQL Server 2023]
```

### 4.1 Estrategia de Escaneo Periódico y Configuración

- El servicio ejecuta un ciclo de escaneo cada **`SCAN_INTERVAL_SECONDS`** (default: **`60`** s).
- En cada ciclo toma una ráfaga breve de **`FRAMES_PER_SCAN`** frames (default: **`3`**) separados por **`FRAME_CAPTURE_INTERVAL_MS`** (default: **`300`** ms) y elige la lectura con mayor consenso/confianza.
- **Todos los parámetros numéricos** del sistema son configurables vía `.env` con valores por defecto listos para usar (`SCAN_INTERVAL_SECONDS`, `CONFIRMATION_SECONDS`, `FRAMES_PER_SCAN`, `FRAME_CAPTURE_INTERVAL_MS`, `OCR_HIGH_CONFIDENCE`, `OCR_MEDIUM_CONFIDENCE`, `MAX_FUZZY_DISTANCE`, `RTSP_RETRY_DELAY_SECONDS`, `RTSP_MAX_RETRY_DELAY_SECONDS`, etc.).
- Entre ciclos, el lector RTSP descarta frames viejos o reconecta limpiamente al iniciar el escaneo para analizar siempre la imagen actual.

### 4.2 Imagen Completa (Sin ROI) y Patentes de Acoplado (`101`)

- **Sin zona de interés (ROI):** toda la imagen de la cámara es parte de la zona de interés. Si en un mismo frame aparecen múltiples patentes, se selecciona la de mayor área/confianza.
- **Manejo del prefijo `101`:** antes de validar el formato argentino, el normalizador detecta y elimina el prefijo `101` (incluyendo confusiones OCR frecuentes al inicio como `1O1`, `I01`, `10I` seguidas de 6 o 7 caracteres), almacenando únicamente la patente base en formato `AA000AA` o `AAA000`.

---

## 5. Modelo de Datos en SQL Server 2023

### 5.1 Tabla Principal: `despachos_camiones` (nombre configurable)

Cumple exactamente el contrato definido para TruckTime y los sistemas de soporte:

| Columna | Tipo SQL Server | Descripción |
| --- | --- | --- |
| `ID` | `BIGINT IDENTITY(1,1) PRIMARY KEY` | Identificador único de la estadía. |
| `patente` | `VARCHAR(7) NOT NULL` | Patente normalizada en mayúsculas sin espacios ni prefijo `101` (`AA000AA` o `AAA000`). |
| `hora_llegada` | `DATETIME2(0) NOT NULL` | Timestamp de detección de ingreso. |
| `hora_salida` | `DATETIME2(0) NULL` | Timestamp de salida (provisoria mientras `confirmacion = 0`, definitiva cuando `confirmacion = 1`). |
| `confirmacion` | `BIT NOT NULL DEFAULT 0` | `0` = estadía abierta o salida dentro de la ventana de gracia; `1` = salida confirmada. |

Índices recomendados:

- `(confirmacion, hora_salida, patente)` para consultas rápidas de los sistemas de soporte y recuperación de estado.
- `(patente, hora_llegada DESC)` para métricas e historial.

**Contrato con sistemas de soporte:**

- Los sistemas de soporte revisan periódicamente esta tabla y utilizan `confirmacion = 1` para saber que la salida es definitiva (o para corregir errores si hubiera una salida provisoria con `confirmacion = 0` que luego fue revertida).

### 5.2 Catálogo de Automejora: `patentes_conocidas` (tabla auxiliar)

- `patente` (`VARCHAR(7) PRIMARY KEY`)
- `total_visitas` (`INT NOT NULL DEFAULT 1`)
- `ultima_vez_vista` (`DATETIME2(0) NOT NULL`)
- Arranca completamente vacía. A medida que TruckTime opera y lee patentes con **alta confianza** (sin fuzzy matching), las va guardando aquí (solo texto, sin imágenes) para acelerar y mejorar futuras lecturas dudosas de camiones que vuelven a aparecer.

---

## 6. Máquina de Estados (Llegada, Salida y Confirmación)

Parámetros configurables en segundos:

- `SCAN_INTERVAL_SECONDS` (default: `60`)
- `CONFIRMATION_SECONDS` (default: `900` — 15 minutos)

### Reglas de transición

1. **Sin estadía abierta (`hora_salida IS NULL` inexistente):**
   - Si un escaneo detecta una patente válida `P`:
     - Se busca si existe un registro reciente para `P` con `confirmacion = 0` y `hora_salida >= DATEADD(SECOND, -@CONFIRMATION_SECONDS, @ahora)` **sin que haya ingresado otra patente distinta después de esa `hora_salida`**.
     - **Si existe:** fue una obstrucción temporal. Se revierte la salida:
       `UPDATE despachos_camiones SET hora_salida = NULL WHERE ID = @id`.
     - **Si no existe** (patente nueva, venció el tiempo de confirmación, o hubo otra patente en el medio): se inserta un nuevo viaje:
       `INSERT INTO despachos_camiones (patente, hora_llegada, confirmacion) VALUES (@P, @ahora, 0)`.

2. **Con estadía abierta (`hora_salida IS NULL` para `P_activa`):**
   - Si el escaneo vuelve a leer `P_activa`: no se modifica la tabla.
   - Si el escaneo **no detecta** `P_activa`:
     `UPDATE despachos_camiones SET hora_salida = @ahora, confirmacion = 0 WHERE ID = @id_activo`.
   - Si el escaneo detecta **directamente otra patente distinta `P_nueva`**:
     - Se cierra y **confirma de inmediato** la estadía de `P_activa` (`hora_salida = @ahora, confirmacion = 1`).
     - Se inserta la nueva estadía de `P_nueva` (`hora_llegada = @ahora, confirmacion = 0`).

3. **Confirmación por vencimiento de tiempo:**
   - En cada ciclo, toda fila con `hora_salida IS NOT NULL AND confirmacion = 0` cuya antigüedad supere `CONFIRMATION_SECONDS` pasa a `confirmacion = 1`:
     `UPDATE despachos_camiones SET confirmacion = 1 WHERE confirmacion = 0 AND hora_salida IS NOT NULL AND DATEDIFF(SECOND, hora_salida, @ahora) >= @CONFIRMATION_SECONDS`.
   - Si aparece una patente distinta mientras hay una fila previa con `confirmacion = 0`, esa fila previa se confirma inmediatamente (`confirmacion = 1`).

4. **Recuperación ante reinicio del servidor:**
   - Al iniciar, TruckTime consulta en SQL Server cualquier fila abierta (`hora_salida IS NULL`) o pendiente de confirmación (`confirmacion = 0`) y reconstruye el estado sin duplicar registros.

---

## 7. Validación de Patentes Argentinas y Automejora (Fuzzy Matching)

1. **Limpieza y retiro de prefijo `101`:**
   - Se eliminan espacios, guiones y caracteres no alfanuméricos.
   - Si el texto resultante tiene 9 o 10 caracteres y comienza con `101` (o variantes OCR `1O1`, `I01`, `10I`), se recorta ese prefijo.
2. **Normalización posicional estricta:**
   - Largo 7 (`AA000AA`): posiciones 0,1,5,6 deben ser letras; 2,3,4 dígitos.
   - Largo 6 (`AAA000`): posiciones 0,1,2 deben ser letras; 3,4,5 dígitos.
   - Se aplica matriz de confusión OCR determinística según lo esperado en cada posición (`0↔O/Q/D`, `1↔I/L`, `2↔Z`, `4↔A`, `5↔S`, `6↔G`, `7↔T`, `8↔B`).
3. **Evaluación de confianza y automejora:**
   - **Confianza alta** (≥ `OCR_HIGH_CONFIDENCE`, default `0.85` y formato válido): se acepta directo y se registra/actualiza en `patentes_conocidas`.
   - **Confianza media** (entre `OCR_MEDIUM_CONFIDENCE` default `0.55` y `OCR_HIGH_CONFIDENCE`): se compara contra `patentes_conocidas` mediante distancia de Damerau-Levenshtein ponderada por confusión OCR (máximo `MAX_FUZZY_DISTANCE`, default `1`).
   - **Regla anti-ambigüedad:** si dos patentes del catálogo empatan con la misma distancia mínima, **se descarta el match** (no se adivina) y se espera al siguiente escaneo.
   - **Confianza baja** (< `OCR_MEDIUM_CONFIDENCE` o largo inválido): se descarta.

---

## 8. Edge Cases y Consideraciones Operativas

| Caso borde / Riesgo | Cómo lo maneja el diseño |
| --- | --- |
| **Caída de red o cámara desconectada** | Si el stream RTSP no responde o entrega frames inválidos, **NO se marca `hora_salida`** del camión activo; se registra alerta en logs y se reintenta con backoff exponencial. |
| **Stream congelado** | Se verifica diferencia entre frames de la ráfaga/ciclos; si la imagen es idéntica byte a byte de forma anómala, se fuerza reconexión RTSP. |
| **Luz nocturna, reflejos o lluvia** | Preprocesamiento adaptativo (CLAHE / ajuste de contraste) sobre el recorte de la patente antes del OCR; ráfaga de `FRAMES_PER_SCAN` frames por escaneo para elegir el más nítido. |
| **Mismo camión múltiples veces en el turno** | Si estuvo fuera > `CONFIRMATION_SECONDS` (o entró otro camión en el medio), se crea una nueva fila con nuevo `ID`. |
| **Desincronización de reloj** | Usar una única fuente de tiempo (`SYSDATETIME()` en SQL Server o reloj del servidor Windows sincronizado por NTP en `-03:00`). |
| **Arranque en frío (sin dataset previo)** | El sistema inicia con `patentes_conocidas` vacía; las primeras patentes leídas con confianza alta van poblando automáticamente el catálogo de texto (sin guardar imágenes). |

---

## 9. Qué queda en manos del implementador (Builder)

- Scripts SQL de creación de tablas (`despachos_camiones`, `patentes_conocidas`) y archivo `.env.example` con todos los parámetros configurables y sus defaults.
- Empaquetado como servicio nativo de Windows (NSSM/WinSW) usando `uv`.
