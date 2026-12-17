# Diseño: Reemplazo de LPR/OCR por Red Neuronal Entrenada a Medida y Tabla `patentes`

**Fecha:** 2026-12-17  
**Proyecto:** TruckTime  
**Estado:** Aprobado

---

## 1. Intención y el porqué

Hoy TruckTime captura ráfagas de frames desde una cámara IP fija en la zona de despacho y procesa cada frame con `fast-alpr` (detector preentrenado + OCR), fallbacks de iluminación (CLAHE/gamma/contraste), reglas de formato argentino (normalización, descarte de prefijo `101`) y *fuzzy matching* contra una tabla autogenerada `patentes_conocidas`.

En producción real con esta cámara, ese enfoque falla por dos motivos concretos:
1. **Variaciones fuertes de iluminación**, que hacen que el OCR confunda letras entre sí.
2. **Posicionamiento del camión**, que a veces deja la patente parcialmente recortada en el borde de la imagen. El modelo genérico no logra leerla, aunque una persona puede deducirla fácilmente porque la flota válida es conocida y acotada (actualmente 5 camiones: `AF894FG`, `AF894FJ`, `AF894FH`, `AF894FI`, `AF894FM`).

El objetivo es reemplazar por completo el pipeline genérico de detección/OCR y heurísticas por una **red neuronal entrenada específicamente con imágenes de esta cámara**, manteniendo el algoritmo de inferencia simple y validando toda lectura mediante **coincidencia exacta** contra una nueva tabla `patentes` en SQL Server.

---

## 2. Objetivos, no-objetivos y anti-objetivos

### Objetivos
- Eliminar por completo el algoritmo actual de reconocimiento: `fast-alpr`, OCR, fallbacks manuales de iluminación, normalización argentina, descarte de prefijo `101`, *fuzzy matching* y tabla `patentes_conocidas`.
- Incorporar un flujo de entrenamiento local (en la PC de desarrollo con CPU) que consuma directamente el dataset de imágenes 4K etiquetadas por nombre de archivo (`YYYYMMDDHHMMSS-<PATENTE>.jpg` y `YYYYMMDDHHMMSS.jpg`), entrene un clasificador liviano y exporte un paquete autocontenido (`model.onnx` + `model_metadata.json`) listo para copiar al servidor de producción.
- Simplificar el servicio de producción para que delegue el reconocimiento a la inferencia ONNX en CPU y valide toda lectura mediante **match exacto** contra la tabla `dbo.patentes (patente VARCHAR(7))`.
- Mantener completamente intacto todo el flujo posterior a la identificación: captura RTSP en ráfaga, detección de stream congelado, máquina de estados con ventana de gracia de 15 minutos, confirmación y persistencia en `dbo.despachos_camiones`.
- Dejar el sistema preparado para altas y bajas poco frecuentes de camiones mediante reentrenamiento limpio del modelo y actualización de la tabla `patentes`.

### No-objetivos
- Reconocer patentes nuevas *sin* reentrenar la red neuronal (descartado por decisión de diseño: con 5 patentes que comparten `AF894F` solo existen 11 caracteres en el dataset).
- Etiquetar *bounding boxes* manualmente sobre las 1.500 imágenes existentes.
- Modificar el contrato de `dbo.despachos_camiones` o la lógica de estadías/confirmación.
- Entrenar modelos en el servidor de producción (el entrenamiento ocurre en la PC de desarrollo y se copian los artefactos exportados).

### Anti-objetivos
- **Perder la nitidez de la última letra (`G/H/I/J/M`)** al comprimir innecesariamente imágenes 4K sin ofrecer control de resolución y recorte (ROI).
- **Desbordar la RAM durante el entrenamiento** (la PC de entrenamiento tiene 16 GB de RAM con ~8 GB libres; cargar 1.500 imágenes 4K descomprimidas en memoria provocaría OOM).
- **Inflar falsamente las métricas de validación** mezclando frames consecutivos de la misma estadía de un camión entre entrenamiento y validación.
- **Registrar patentes no autorizadas**: ninguna predicción fuera de la tabla `patentes` (o por debajo del umbral de confianza) puede insertarse en `despachos_camiones`.
- **Agregar PyTorch al servidor de producción**: producción debe seguir siendo liviana, usando únicamente `onnxruntime` en CPU.

---

## 3. Restricciones

- **Servidor de producción:** Windows, 100% CPU, `onnxruntime`, `opencv-python-headless`, `pyodbc`, Microsoft SQL Server 2023. Escaneo periódico cada ~60 segundos.
- **Entorno de entrenamiento:** pensado principalmente para **Google Colab con GPU T4** (CUDA + *mixed precision* FP16/AMP, entrenando en minutos a `1280x720` o `1920x1080`) y compatible con **CPU local** como alternativa (PC Windows con AMD Ryzen 7 5800H, 8 núcleos / 16 hilos, 16 GB RAM). El resultado exportado (`plate_classifier.onnx` + `plate_classifier.json`) se copia al servidor de producción.
- **Dataset actual:** ~1.500 imágenes en `3840x2160` (4K) en una única carpeta plana, con la etiqueta en el nombre del archivo:
  - `YYYYMMDDHHMMSS-<PATENTE>.jpg` → patente presente (ej. `20261217094115-AF894FG.jpg`).
  - `YYYYMMDDHHMMSS.jpg` → sin patente reconocible (ej. `20261217094115.jpg`).
- **Base de datos:** nueva tabla `dbo.patentes` con columna `patente VARCHAR(7)` como fuente de verdad de patentes válidas. Solo match exacto.
- **Compatibilidad del flujo posterior:** `camera.py`, `state_machine.py` (reglas de llegada, salida provisoria, gracia de 15 min y confirmación) y `dbo.despachos_camiones` se preservan sin cambios funcionales.

---

## 4. Enfoques considerados

### Opción 1 (Elegida): Clasificador CNN liviano con *transfer learning* + resolución/ROI configurables, exportado a ONNX
- **Resumen:** Fine-tuning en CPU de una CNN liviana (por defecto `mobilenet_v3_large`) sobre las imágenes etiquetadas por nombre de archivo, con *data augmentation* de iluminación y desplazamientos, entrada de resolución configurable y recorte ROI opcional sobre el 4K nativo. Exporta `model.onnx` + `model_metadata.json` para inferencia CPU en producción y validación exacta contra `dbo.patentes`.
- **Trade-offs:** Máxima simplicidad en producción, no requiere etiquetar cajas, aprovecha las 1.500 imágenes existentes y se adapta a la cámara real. Requiere reentrenar ante altas y bajas de camiones (aceptado y preferido por el usuario para maximizar precisión).

### Opción 2 (Descartada): Dos etapas propias (detector de patente + clasificador de recorte)
- **Resumen:** Entrenar un detector de cajas para recortar la patente y luego un clasificador sobre ese recorte.
- **Por qué se descartó:** Exige anotar *bounding boxes* en las 1.500 imágenes y duplica la complejidad del pipeline. En una cámara fija, un recorte ROI configurable logra conservar la nitidez del 4K sin anotaciones manuales.

### Opción 3 (Descartada): Red lectora de caracteres (CRNN/CTC) + decodificación restringida contra `patentes`
- **Resumen:** Predecir probabilidades por carácter y puntuar las patentes existentes en SQL para soportar altas sin reentrenar.
- **Por qué se descartó:** Las 5 patentes actuales solo cubren 11 de 36 caracteres posibles, por lo que requeriría OCR preentrenado o generación sintética y recortes de patente, contradiciendo el objetivo de simplicidad y de descartar modelos OCR preentrenados.

---

## 5. Diseño detallado

### 5.1 Base de datos (`sql/001_init.sql` y `src/repository.py`)

**Decidido por el usuario:**
- Crear la tabla `dbo.patentes` con columna `patente VARCHAR(7)` (clave primaria `PRIMARY KEY`, `NOT NULL`).
- Toda lectura debe validarse contra esta tabla con **match exacto**; si no está en la tabla, no es válida y no se registra.
- Mantener `dbo.despachos_camiones` y sus índices sin cambios.

**Propuestas / llamadas de diseño (decisiones nuestras para revisar):**
- En `sql/001_init.sql`, agregar la creación idempotente (`IF OBJECT_ID(N'dbo.patentes', N'U') IS NULL`) de `dbo.patentes` y eliminar la creación de `dbo.patentes_conocidas` para instalaciones nuevas. Para bases existentes en producción, incluir también un script incremental idempotente `sql/002_patentes.sql` que crea `dbo.patentes` sin borrar automáticamente `dbo.patentes_conocidas` (evitando pérdida de historial no pedida). La carga de filas en `dbo.patentes` queda a cargo del operador (documentada con un `INSERT` de ejemplo en `README.md`, sin *seeding* hardcodeado en el DDL).
- En `DispatchRepository` / `SqlServerRepository`:
  - Reemplazar `known_plates_table` por `plates_table: str = "patentes"`.
  - Reemplazar `get_known_plates() -> list[str]` por `get_valid_plates() -> set[str]`, ejecutando `SELECT patente FROM [patentes]` y devolviendo los valores exactos almacenados.
  - Eliminar `upsert_known_plate` de `DispatchRepository`, `SqlServerRepository` y `TruckStateMachine` (ya no existe catálogo autogenerado).
- En `TruckStateMachine.process_scan`: eliminar el parámetro `is_high_confidence` y el bloque `upsert_known_plate`; toda la lógica de `confirm_expired_exits`, `get_open_stay`, `_handle_open_stay` y `_handle_arrival` permanece idéntica.

### 5.2 Inferencia en producción (`src/lpr.py` y `src/service.py`)

**Decidido por el usuario:**
- Descartar por completo `fast-alpr`, OCR, fallbacks de iluminación, normalización argentina, descarte de `101` y *fuzzy matching*.
- Delegar el reconocimiento a la red neuronal entrenada y validar match exacto contra `patentes`.

**Propuestas / llamadas de diseño:**
- Eliminar `src/plate_validator.py` y quitar `fast-alpr[onnx]` de las dependencias de producción en `pyproject.toml`.
- Reescribir `src/lpr.py` como un clasificador ONNX minimalista (`PlateRecognizer` o `PlateClassifier`) que recibe `model_path`, `metadata_path` y `confidence_threshold`:
  - Carga de forma perezosa `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])` y lee `model_metadata.json`.
  - **Preprocesado idéntico al de entrenamiento** (leído de `model_metadata.json`):
    1. Si `roi` está definido (`[x1, y1, x2, y2]` normalizado en `[0.0, 1.0]`), recorta esa región del frame original en resolución nativa.
    2. Redimensiona a `(input_width, input_height)` con interpolación lineal (`cv2.INTER_AREA` al achicar).
    3. Convierte BGR → RGB, escala a `[0.0, 1.0]`, normaliza con `mean` y `std` de `model_metadata.json` y transpone a `NCHW` (`float32`).
  - **Consenso por ráfaga (`recognize_burst(frames, valid_plates)`):**
    1. Para cada frame válido de la ráfaga, obtiene el vector de probabilidades `softmax(logits)`.
    2. Promedia los vectores de probabilidad de todos los frames de la ráfaga (*soft voting*).
    3. Toma la clase de mayor probabilidad promedio `(best_class, best_prob)`.
    4. Si `best_class == none_class` o `best_prob < confidence_threshold` → retorna `RecognitionResult(plate=None, confidence=best_prob)`.
    5. Valida `best_class in valid_plates` (**match exacto**). Si no está en `valid_plates`, registra un `logger.warning("predicted_plate_not_in_valid_table", plate=best_class, confidence=best_prob)` y retorna `RecognitionResult(plate=None, confidence=best_prob)`.
    6. Si coincide exactamente, retorna `RecognitionResult(plate=best_class, confidence=best_prob)`.
- En `src/service.py`:
  - Consulta `valid_plates = self.repo.get_valid_plates()` en cada ciclo (refleja cambios en SQL inmediatamente sin reiniciar el servicio).
  - Llama a `self.recognizer.recognize_burst(frames, valid_plates)` y pasa `result.plate` a `self.state_machine.process_scan(result.plate, scan_time)`.
  - Mantiene `_save_debug_image` en modo `DEBUG` con el formato `YYYYMMDDHHMMSS-<PATENTE>.jpg` / `YYYYMMDDHHMMSS.jpg`, compatible directamente con futuros reentrenamientos.

### 5.3 Formato del paquete de modelo (`model.onnx` + `model_metadata.json`)

**Propuesta de diseño:**
El entrenamiento produce dos archivos portables pensados para copiarse directamente al servidor de producción (por ejemplo en `models/`):
1. `plate_classifier.onnx`: grafo ONNX con entrada `input` de forma `[batch, 3, input_height, input_width]` (`float32`) y salida `logits` de forma `[batch, num_classes]` (`float32`).
2. `plate_classifier.json`: metadata de inferencia y trazabilidad:
   ```json
   {
     "schema_version": 1,
     "architecture": "mobilenet_v3_large",
     "classes": ["NONE", "AF894FG", "AF894FH", "AF894FI", "AF894FJ", "AF894FM"],
     "none_class": "NONE",
     "input_width": 640,
     "input_height": 360,
     "roi": null,
     "mean": [0.485, 0.456, 0.406],
     "std": [0.229, 0.224, 0.225],
     "recommended_threshold": 0.75,
     "trained_at": "2026-12-17T12:00:00",
     "metrics": {
       "val_accuracy": 0.985,
       "val_macro_f1": 0.982
     }
   }
   ```
Guardar `roi`, `input_width`, `input_height`, `mean`, `std` y `classes` en el JSON garantiza que producción nunca quede desfasada respecto del preprocesado usado en entrenamiento.

### 5.4 Pipeline de entrenamiento y exportación (`src/train.py`)

**Decidido por el usuario:**
- Entrenamiento en Google Colab (GPU) o PC local (CPU) y copia posterior del modelo exportado al servidor de producción.
- Dataset en carpeta plana con nombres `YYYYMMDDHHMMSS-<PATENTE>.jpg` y `YYYYMMDDHHMMSS.jpg`.
- Reentrenamiento tanto para altas como para bajas de patentes.

**Propuestas / llamadas de diseño:**
- **Dependencias aisladas:** agregar un grupo opcional `[project.optional-dependencies] train = ["torch", "torchvision", "scikit-learn"]` en `pyproject.toml` para que el servidor de producción nunca necesite instalar PyTorch.
- **Soporte automático GPU (Colab) / CPU:**
  - `src/train.py` detecta automáticamente `cuda` (GPU) y habilita *mixed precision* (`torch.amp.autocast("cuda")`) + `GradScaler`, con `--grad-accum-steps` configurable para permitir resoluciones altas (ej. `1280x720`, `1920x1080` o superior) sin agotar VRAM en una T4 de 15 GB. Si no hay GPU, cae automáticamente a CPU (`float32`).
  - Se incluye documentación y un notebook mínimo listo para abrir en Colab (`notebooks/train_colab.ipynb`) que ejecuta la misma CLI (`python -m src.train ...`) descomprimiendo el dataset en `/content/` (disco local rápido) y guardando los artefactos en Google Drive.
- **Parser de dataset:**
  - Lee archivos `.jpg` / `.jpeg` / `.png` de `--data-dir`.
  - Parsea el nombre base (`stem`):
    - `^\d{14}$` → etiqueta `"NONE"`.
    - `^\d{14}-([A-Za-z0-9]{1,7})$` → etiqueta en mayúsculas `<PATENTE>` (validando largo ≤ 7 para coincidir con `VARCHAR(7)`).
    - Archivos que no cumplan el patrón se omiten con advertencia clara en el log.
  - Opcionalmente acepta `--plates AF894FG,AF894FH,...` para restringir el entrenamiento solo a esas patentes: las imágenes de patentes fuera de esa lista se **omiten** (decisión nuestra: comportamiento predecible equivalente a retirar sus archivos de la carpeta; si un camión dado de baja siguiera pasando por la cámara y se quisiera entrenarlo explícitamente como negativo, sus imágenes se renombran sin sufijo de patente).
- **Split train/validación sin fuga temporal:**
  - Extrae el timestamp de cada imagen y agrupa por clase en "sesiones" (imágenes consecutivas de la misma clase separadas por menos de un umbral, ej. 30 minutos, pertenecen a la misma sesión).
  - Asigna sesiones completas a `train` (~80%) o `val` (~20%) de forma estratificada por clase, evitando que dos fotos del mismo camión tomadas con 1 minuto de diferencia caigan una en train y otra en val. Si una clase tiene solo una sesión, hace fallback a split cronológico 80/20 dentro de esa clase.
- **Eficiencia en GPU (Colab T4) y CPU (Ryzen 7 5800H / 16 GB RAM):**
  - Carga perezosa (*streaming*) imagen por imagen desde disco en el `Dataset` de PyTorch (aplica ROI sobre 4K → resize → transformaciones), manteniendo el uso de RAM acotado (< 2 GB).
  - Resolución configurable por CLI (`--width 1280 --height 720` por defecto en GPU o `640x360` configurable, respetando 16:9; también `--roi x1,y1,x2,y2` normalizado para recortar primero en 4K nativo sin perder detalle de la patente).
  - *Transfer learning* con `mobilenet_v3_large` (pesos ImageNet por defecto; `--arch` configurable entre `mobilenet_v3_small`, `mobilenet_v3_large`, `resnet18`):
    - **Fase 1:** backbone congelado, entrena solo la cabeza clasificadora (converge rápido en CPU).
    - **Fase 2:** descongelado parcial/total con *learning rate* bajo y *early stopping* según macro-F1 de validación.
    - Pérdida `CrossEntropyLoss` con pesos inversos a la frecuencia de clase para manejar desbalance entre patentes y negativos (`NONE`).
  - *Data augmentation* solo en train: `ColorJitter` (brillo/contraste/saturación), variación de gamma/iluminación, traslación y escala leve (`RandomAffine` sin rotación excesiva y **sin** volteo horizontal, para no espejar caracteres).
- **Exportación y verificación:**
  - Calibra `recommended_threshold` sobre el conjunto de validación buscando el umbral que maximiza macro-F1 (con fallback a `0.75` si no hay variación suficiente).
  - Exporta el mejor checkpoint a `plate_classifier.onnx` y escribe `plate_classifier.json`.
  - Verifica inmediatamente el `.onnx` cargándolo con `onnxruntime` y comparando las salidas contra PyTorch en una muestra de validación.
  - Imprime resumen claro: distribución de clases en train/val, accuracy, macro-F1, precisión/recall por patente y matriz de confusión.

### 5.5 Configuración (`.env` y `src/config.py`)

- **Variables eliminadas:** `KNOWN_PLATES_TABLE_NAME`, `OCR_HIGH_CONFIDENCE`, `OCR_MEDIUM_CONFIDENCE`, `MAX_FUZZY_DISTANCE`, `DETECTOR_MODEL`.
- **Variables agregadas:**
  - `PLATES_TABLE_NAME` (default `patentes`)
  - `MODEL_PATH` (default `models/plate_classifier.onnx`)
  - `MODEL_METADATA_PATH` (default `models/plate_classifier.json`)
  - `MODEL_CONFIDENCE_THRESHOLD` (opcional, default `None`: si no se define en `.env`, producción usa `recommended_threshold` del archivo `plate_classifier.json`; si se define un valor en `[0.0, 1.0]`, sobreescribe al de metadata — decisión nuestra para que el umbral calibrado del modelo funcione sin configuración manual y a la vez pueda ajustarse en producción).
- **Variables sin cambios:** `RTSP_URL`, `SQL_CONNECTION_STR`, `DISPATCH_TABLE_NAME`, `SCAN_INTERVAL_SECONDS`, `CONFIRMATION_SECONDS`, `FRAMES_PER_SCAN`, `FRAME_CAPTURE_INTERVAL_MS`, `RTSP_RETRY_DELAY_SECONDS`, `RTSP_MAX_RETRY_DELAY_SECONDS`, `LOG_LEVEL`, `DEBUG_IMAGES_DIR`.

---

## 6. Qué queda a criterio del implementador

- Hiperparámetros por defecto de entrenamiento (cantidad de épocas por fase, *learning rates*, `batch_size`, `weight_decay`, paciencia de *early stopping* y número de `num_workers` seguro en Windows).
- Opset exacto de exportación ONNX compatible con la versión instalada de `torch` y `onnxruntime`.
- Diseño de los tests unitarios (mocks de `onnxruntime.InferenceSession`, tests de parser de nombres de archivo, split por sesiones, preprocesado con/sin ROI y smoke test de entrenamiento/exportación con imágenes sintéticas pequeñas).
- Formato exacto de la salida de consola de métricas y matriz de confusión en `src/train.py`.
- Actualización de `README.md` y `.env.example` reflejando el nuevo esquema SQL, configuración y flujo de entrenamiento/despliegue.
