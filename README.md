# Python-WhisperX-Transcription-FastAPI-REST-API-Docker-Container

# Audio Analyzer AI — Transcription & Speaker Diarization Server

[Leer en Español](README.es.md)

A high-performance, GPU-accelerated REST API built with **FastAPI**, **WhisperX**, and **Pyannote Audio** for multilingual speech-to-text transcription, word-level timestamp alignment, and chronological speaker diarization.

Designed to run inside **Docker** with NVIDIA GPU support, ready to scale from standard CUDA GPUs up to **NVIDIA DGX Spark (128 GB Unified Memory)** running `large-v3`.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Environment Variables](#environment-variables)
- [Installation & Deployment](#installation--deployment)
- [API Reference](#api-reference)
- [Node.js Client Integration](#nodejs-client-integration)
- [Technical Decisions & Patches](#technical-decisions--patches)
- [Scaling to NVIDIA DGX Spark](#scaling-to-nvidia-dgx-spark)

---

## Architecture Overview

```text
┌──────────────┐      JSON       ┌────────────────┐   multipart/form-data   ┌─────────────────────────────┐
│  Web Client  │ ──────────────► │  Node.js Proxy │ ──────────────────────► │     FastAPI Server (GPU)    │
│ (EJS / JS)   │ ◀────────────── │   (Backend)    │ ◀────────────────────── │  WhisperX + Pyannote 3.1    │
└──────────────┘                 └────────────────┘                         └─────────────────────────────┘
```

1. **Web Client:** Uploads audio files (`MP3`, `WAV`, `OGG`, `M4A`), selects the target language (`es`, `en`, `de`, `fr`), and optionally defines custom names for the first two speakers.
2. **Node.js Proxy:** Handles file buffering, retry logic on network drops, request cancellation (`AbortSignal`), and forwards the payload as `multipart/form-data` to the FastAPI container.
3. **FastAPI GPU Server:**
   - **Step 1 (Transcription):** Runs `whisperx` on GPU (`cuda`) with dynamic language selection.
   - **Abort Check:** Verifies whether the client disconnected (`request.is_disconnected()`) before running heavy diarization.
   - **Step 2 (Alignment & Diarization):** Aligns exact word-level timestamps using dynamically cached `wav2vec2` models, identifies speakers via `pyannote/speaker-diarization-3.1`, orders speakers chronologically, and maps custom names.

---

## Key Features

- **Multilingual Transcription:** Supports dynamic per-request language switching (`es`, `en`, `de`, `fr`, etc.) without reloading the base Whisper model.
- **Dynamic Alignment Model Caching:** Preloads the default language alignment model on startup and dynamically loads/caches additional languages in VRAM upon first request.
- **Chronological Speaker Diarization:** Automatically orders detected speakers by their first appearance in the audio and replaces `SPEAKER_00` / `SPEAKER_01` with custom labels at both segment and word levels.
- **Non-Blocking Concurrency:** Uses `anyio.to_thread.run_sync` for heavy I/O and GPU inference alongside a `threading.Lock()` (`gpu_lock`) to serialize GPU execution and prevent `CUDA Out Of Memory` crashes.
- **Client Disconnect Awareness:** Aborts processing between transcription and diarization if the upstream client cancels the request.
- **Persistent Model Caching:** Mounts local volumes (`./models_cache`) so multi-gigabyte Hugging Face and Torch checkpoints persist across container rebuilds.

---

## Project Structure

```text
.
├── Dockerfile              # CUDA 12.8 + PyTorch 2.7 image with dual cuDNN 8 & 9 support
├── docker-compose.yml      # Service orchestration, GPU reservation, shm_size, and healthchecks
├── requirements.txt        # Pinned Python dependencies (FastAPI, WhisperX, Pyannote, Pandas)
├── main.py                 # FastAPI application, lifespan patches, security, and ML pipeline
├── .env                    # Environment secrets and model configuration (not committed)
└── models_cache/           # Persistent volume for Hugging Face & Torch models
    ├── huggingface/
    └── torch/
```

---

## Prerequisites

- **OS:** Linux (Ubuntu 22.04+ recommended) or WSL2 with NVIDIA GPU support.
- **Hardware:** NVIDIA GPU with CUDA support (8 GB+ VRAM for `medium`, 16 GB+ or DGX Spark 128 GB for `large-v3`).
- **Software:**
  - Docker Engine (`>= 24.0`) & Docker Compose v2 (`>= 2.20`)
  - NVIDIA Container Toolkit configured for Docker
- **Hugging Face Account:**
  - A valid `HF_TOKEN` with accepted user conditions for `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`.

---

## Environment Variables

Create a `.env` file in the root directory next to `docker-compose.yml`:

```env
# Required: Hugging Face token to download Pyannote diarization models
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# Required: Secret API key expected in the 'X-Api-Key' request header
API_SECRET_KEY=your_super_secret_api_key

# Model Configuration
WHISPER_MODEL=medium          # Options: tiny, base, small, medium, large-v3
WHISPER_COMPUTE=float16       # Options: float16 (GPU), int8 (low VRAM)
WHISPER_BATCH_SIZE=4          # Increase to 16 or 32 on high-VRAM GPUs / DGX Spark
WHISPER_LANGUAGE=es           # Fallback language if omitted in the HTTP request
WHISPER_DEVICE=cuda           # Options: cuda, cpu
```

> **Security Note:** If `API_SECRET_KEY` is left unset or empty, authentication is bypassed and endpoints remain open. Always set a strong key in production.

---

## Installation & Deployment

1. **Clone the repository and configure `.env`:**
   ```bash
   git clone <your-repository-url>
   cd <your-project-directory>
   cp .env.example .env
   nano .env
   ```

2. **Build and start the container:**
   ```bash
   docker compose up --build -d
   ```

3. **Monitor startup logs:**
   ```bash
   docker compose logs -f
   ```
   Wait until you see:
   ```text
   All models are ready in VRAM.
   Uvicorn running on http://0.0.0.0:8000
   ```

4. **Verify service health:**
   ```bash
   curl http://localhost:8000/health
   ```

---

## API Reference

### 1. Health Check
Checks whether the server is running and all ML models are loaded into VRAM.

- **Endpoint:** `GET /health`
- **Authentication:** None
- **Response (`200 OK`):**
  ```json
  {
    "status": "ok",
    "device": "cuda",
    "model": "medium",
    "diarization_enabled": true
  }
  ```

---

### 2. Transcribe & Diarize Audio
Transcribes an audio file, aligns word-level timestamps, and assigns speaker labels.

- **Endpoint:** `POST /transcribe`
- **Headers:**
  - `X-Api-Key`: `<API_SECRET_KEY>`
- **Body (`multipart/form-data`):**

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `file` | `File` | **Yes** | — | Audio file (`mp3`, `wav`, `ogg`, `m4a`, etc.). |
| `language` | `string` | No | `es` | ISO language code (`es`, `en`, `de`, `fr`, etc.). |
| `speaker00` | `string` | No | `SPEAKER_00` | Custom name for the **1st speaker** heard in the audio. |
| `speaker01` | `string` | No | `SPEAKER_01` | Custom name for the **2nd speaker** heard in the audio. |

- **Example Request (`cURL`):**
  ```bash
  curl -X POST http://localhost:8000/transcribe     -H "X-Api-Key: your_super_secret_api_key"     -F "file=@sample.mp3"     -F "language=en"     -F "speaker00=Agent"     -F "speaker01=Customer"
  ```

- **Success Response (`200 OK`):**
  ```json
  {
    "language": "en",
    "segments": [
      {
        "start": 0.42,
        "end": 3.18,
        "text": "Hello, thank you for calling support. How can I help you?",
        "speaker": "Agent",
        "words": [
          { "word": "Hello,", "start": 0.42, "end": 0.85, "score": 0.94, "speaker": "Agent" },
          { "word": "thank", "start": 0.90, "end": 1.15, "score": 0.98, "speaker": "Agent" }
        ]
      },
      {
        "start": 3.50,
        "end": 6.10,
        "text": "Hi, I need help with my account.",
        "speaker": "Customer",
        "words": [
          { "word": "Hi,", "start": 3.50, "end": 3.80, "score": 0.96, "speaker": "Customer" }
        ]
      }
    ]
  }
  ```

- **Error Responses:**
  - `400 Bad Request`: Uploaded audio file is empty (`0 bytes`).
  - `401 Unauthorized`: Missing or invalid `X-Api-Key` header.
  - `500 Internal Server Error`: Inference or audio decoding failure.

---

## Node.js Client Integration

Example snippet using native Node.js `fetch` and `FormData` with retry and abort handling:

```javascript
const fileBuffer = await fs.promises.readFile(audioPath);
const formData = new FormData();
formData.append('file', new Blob([fileBuffer]), path.basename(audioPath));
formData.append('language', language || 'es');
formData.append('speaker00', speaker00?.trim() || 'SPEAKER_00');
formData.append('speaker01', speaker01?.trim() || 'SPEAKER_01');

const response = await fetch(process.env.SPARK_WHISPER_URL, {
  method: 'POST',
  headers: {
    'X-API-Key': process.env.SPARK_API_KEY,
    'Connection': 'close'
  },
  body: formData,
  signal: AbortSignal.any([abortController.signal, AbortSignal.timeout(300000)])
});

const result = await response.json();
```

---

## Technical Decisions & Patches

1. **Dual cuDNN 8 & cuDNN 9 Coexistence (`Dockerfile`):**
   - Base image `pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime` ships with **cuDNN 9**, while `ctranslate2` (used by `faster-whisper` / `whisperx`) requires **cuDNN 8** (`libcudnn_ops_infer.so.8`).
   - `nvidia-cudnn-cu12<9` is installed into an isolated `/opt/cudnn8` directory and prepended to `LD_LIBRARY_PATH` so both libraries coexist without conflicts.
2. **PyTorch 2.6+ `weights_only` Patch (`main.py`):**
   - PyTorch 2.6+ defaults to `torch.load(..., weights_only=True)`, which rejects legacy OmegaConf/Lightning objects inside WhisperX and Pyannote checkpoints. `lifespan` temporarily monkey-patches `torch.load` with `weights_only=False` during model initialization and restores it in a `finally` block.
3. **Hugging Face `use_auth_token` Translation (`main.py`):**
   - `pyannote.audio==3.3.2` passes `use_auth_token` to `hf_hub_download`, which was removed in modern `huggingface_hub` versions. A temporary wrapper translates `use_auth_token` to `token` during startup.
4. **Shared Memory (`shm_size: '8gb'`) & Allocator Config:**
   - Prevents `/dev/shm` bus errors during multi-model PyTorch operations and sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to avoid VRAM fragmentation across varying audio lengths.
5. **Single Uvicorn Worker:**
   - Runs with 1 worker (`uvicorn main:app --host 0.0.0.0 --port 8000`) to avoid duplicating multi-gigabyte models across processes in VRAM.

---

## Scaling to NVIDIA DGX Spark

When migrating to an **NVIDIA DGX Spark (128 GB Unified Memory / Grace Blackwell ARM64)**:

1. **Architecture:** Both the base PyTorch CUDA 12.8 image and `ffmpeg` natively support `linux/arm64`. Rebuild the image directly on the Spark host (`docker compose up --build -d`).
2. **Update `.env` for Maximum Accuracy & Throughput:**
   ```env
   WHISPER_MODEL=large-v3
   WHISPER_COMPUTE=float16
   WHISPER_BATCH_SIZE=16
   ```
3. **Healthcheck Grace Period:** Keep `start_period: 300s` (or `500s`) in `docker-compose.yml` so initial model downloads (`~3.5 GB` for `large-v3` + alignment + Pyannote) complete without triggering false `unhealthy` flags.



=============================================================================================================


# Audio Analyzer AI — Servidor de Transcripción y Diarización de Hablantes

[Read in English](README.md)

API REST de alto rendimiento acelerada por GPU y construida con **FastAPI**, **WhisperX** y **Pyannote Audio** para transcripción multilingüe de voz a texto, alineación de marcas de tiempo por palabra y diarización cronológica de hablantes.

Diseñada para ejecutarse en **Docker** con soporte para GPU NVIDIA, lista para escalar desde GPUs CUDA estándar hasta **NVIDIA DGX Spark (128 GB de Memoria Unificada)** ejecutando el modelo `large-v3`.

---

## Índice de Contenidos

- [Arquitectura General](#arquitectura-general)
- [Características Principales](#características-principales)
- [Estructura del Proyecto](#estructura-del-proyecto)
- [Requisitos Previos](#requisitos-previos)
- [Variables de Entorno](#variables-de-entorno)
- [Instalación y Despliegue](#instalación-y-despliegue)
- [Referencia de la API](#referencia-de-la-api)
- [Integración con Cliente Node.js](#integración-con-cliente-nodejs)
- [Decisiones Técnicas y Parches](#decisiones-técnicas-y-parches)
- [Escalado a NVIDIA DGX Spark](#escalado-a-nvidia-dgx-spark)

---

## Arquitectura General

```text
┌──────────────┐      JSON       ┌────────────────┐   multipart/form-data   ┌─────────────────────────────┐
│ Cliente Web  │ ──────────────► │  Proxy Node.js │ ──────────────────────► │    Servidor FastAPI (GPU)   │
│ (EJS / JS)   │ ◀────────────── │   (Backend)    │ ◀────────────────────── │  WhisperX + Pyannote 3.1    │
└──────────────┘                 └────────────────┘                         └─────────────────────────────┘
```

1. **Cliente Web:** Permite subir archivos de audio (`MP3`, `WAV`, `OGG`, `M4A`), elegir el idioma (`es`, `en`, `de`, `fr`) y definir opcionalmente los nombres personalizados de los dos primeros hablantes.
2. **Proxy Node.js:** Gestiona la lectura del archivo, reintentos ante caídas de red, cancelación de peticiones (`AbortSignal`) y envía los datos como `multipart/form-data` al contenedor FastAPI.
3. **Servidor GPU FastAPI:**
   - **Paso 1 (Transcripción):** Ejecuta `whisperx` en GPU (`cuda`) con selección dinámica de idioma.
   - **Control de Cancelación:** Comprueba si el cliente se desconectó (`request.is_disconnected()`) antes de iniciar la diarización.
   - **Paso 2 (Alineación y Diarización):** Alinea los tiempos exactos de cada palabra usando modelos `wav2vec2` cacheados dinámicamente, identifica hablantes con `pyannote/speaker-diarization-3.1`, los ordena cronológicamente y aplica los nombres personalizados.

---

## Características Principales

- **Transcripción Multilingüe:** Permite cambiar el idioma en cada petición (`es`, `en`, `de`, `fr`, etc.) sin necesidad de recargar el modelo base de Whisper.
- **Caché Dinámica de Modelos de Alineación:** Precarga el modelo de alineación del idioma por defecto al iniciar y descarga/cachea en VRAM otros idiomas bajo demanda en su primera petición.
- **Diarización Cronológica de Hablantes:** Ordena automáticamente a los hablantes según el orden exacto en que intervienen en el audio y reemplaza `SPEAKER_00` / `SPEAKER_01` por los nombres enviados tanto en cada segmento como palabra por palabra.
- **Concurrencia sin Bloqueos:** Utiliza `anyio.to_thread.run_sync` para tareas pesadas de disco y GPU junto con un `threading.Lock()` (`gpu_lock`) para serializar el uso de la tarjeta gráfica y evitar errores `CUDA Out Of Memory`.
- **Detección de Desconexión del Cliente:** Aborta el proceso entre la transcripción y la diarización si el cliente cancela la petición.
- **Caché Persistente de Modelos:** Monta volúmenes locales (`./models_cache`) para conservar los modelos descargados de Hugging Face y Torch entre reconstrucciones del contenedor.

---

## Estructura del Proyecto

```text
.
├── Dockerfile              # Imagen CUDA 12.8 + PyTorch 2.7 con soporte dual cuDNN 8 y 9
├── docker-compose.yml      # Orquestación, reserva de GPU, shm_size y healthchecks
├── requirements.txt        # Dependencias fijadas de Python (FastAPI, WhisperX, Pyannote, Pandas)
├── main.py                 # Aplicación FastAPI, parches de inicio, seguridad y pipeline IA
├── .env                    # Secretos y configuración del modelo (no subir a Git)
└── models_cache/           # Volumen persistente para modelos de Hugging Face y Torch
    ├── huggingface/
    └── torch/
```

---

## Requisitos Previos

- **Sistema Operativo:** Linux (Ubuntu 22.04+ recomendado) o WSL2 con soporte para GPU NVIDIA.
- **Hardware:** GPU NVIDIA compatible con CUDA (8 GB+ VRAM para `medium`, 16 GB+ o DGX Spark 128 GB para `large-v3`).
- **Software:**
  - Docker Engine (`>= 24.0`) y Docker Compose v2 (`>= 2.20`)
  - NVIDIA Container Toolkit configurado para Docker
- **Cuenta en Hugging Face:**
  - Un token válido (`HF_TOKEN`) habiendo aceptado previamente las condiciones de uso de `pyannote/speaker-diarization-3.1` y `pyannote/segmentation-3.0`.

---

## Variables de Entorno

Crea un archivo `.env` en la raíz del proyecto junto a `docker-compose.yml`:

```env
# Obligatorio: Token de Hugging Face para descargar los modelos de diarización de Pyannote
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# Obligatorio: Clave secreta esperada en la cabecera HTTP 'X-Api-Key'
API_SECRET_KEY=tu_clave_secreta_muy_segura

# Configuración del Modelo
WHISPER_MODEL=medium          # Opciones: tiny, base, small, medium, large-v3
WHISPER_COMPUTE=float16       # Opciones: float16 (GPU), int8 (bajo consumo de VRAM)
WHISPER_BATCH_SIZE=4          # Subir a 16 o 32 en GPUs de alta capacidad / DGX Spark
WHISPER_LANGUAGE=es           # Idioma por defecto si no se envía en la petición HTTP
WHISPER_DEVICE=cuda           # Opciones: cuda, cpu
```

> **Nota de Seguridad:** Si `API_SECRET_KEY` se deja vacía o sin definir, se omite la validación y la API queda abierta sin contraseña. Define siempre una clave robusta en producción.

---

## Instalación y Despliegue

1. **Clonar el repositorio y configurar `.env`:**
   ```bash
   git clone <url-de-tu-repositorio>
   cd <directorio-del-proyecto>
   cp .env.example .env
   nano .env
   ```

2. **Construir y arrancar el contenedor:**
   ```bash
   docker compose up --build -d
   ```

3. **Supervisar los logs de arranque:**
   ```bash
   docker compose logs -f
   ```
   Espera hasta ver:
   ```text
   All models are ready in VRAM.
   Uvicorn running on http://0.0.0.0:8000
   ```

4. **Verificar el estado del servicio:**
   ```bash
   curl http://localhost:8000/health
   ```

---

## Referencia de la API

### 1. Health Check
Comprueba si el servidor está activo y todos los modelos han cargado correctamente en VRAM.

- **Endpoint:** `GET /health`
- **Autenticación:** Ninguna
- **Respuesta (`200 OK`):**
  ```json
  {
    "status": "ok",
    "device": "cuda",
    "model": "medium",
    "diarization_enabled": true
  }
  ```

---

### 2. Transcribir y Diarizar Audio
Transcribe un archivo de audio, alinea tiempos por palabra y asigna etiquetas de hablante.

- **Endpoint:** `POST /transcribe`
- **Cabeceras:**
  - `X-Api-Key`: `<API_SECRET_KEY>`
- **Cuerpo (`multipart/form-data`):**

| Campo | Tipo | Obligatorio | Por defecto | Descripción |
| :--- | :--- | :--- | :--- | :--- |
| `file` | `File` | **Sí** | — | Archivo de audio (`mp3`, `wav`, `ogg`, `m4a`, etc.). |
| `language` | `string` | No | `es` | Código ISO del idioma (`es`, `en`, `de`, `fr`, etc.). |
| `speaker00` | `string` | No | `SPEAKER_00` | Nombre personalizado para el **1º hablante** en intervenir. |
| `speaker01` | `string` | No | `SPEAKER_01` | Nombre personalizado para el **2º hablante** en intervenir. |

- **Ejemplo de Petición (`cURL`):**
  ```bash
  curl -X POST http://localhost:8000/transcribe     -H "X-Api-Key: tu_clave_secreta_muy_segura"     -F "file=@ejemplo.mp3"     -F "language=es"     -F "speaker00=Agente"     -F "speaker01=Cliente"
  ```

- **Respuesta Exitosa (`200 OK`):**
  ```json
  {
    "language": "es",
    "segments": [
      {
        "start": 0.42,
        "end": 3.18,
        "text": "Hola, gracias por llamar a soporte. ¿En qué puedo ayudarle?",
        "speaker": "Agente",
        "words": [
          { "word": "Hola,", "start": 0.42, "end": 0.85, "score": 0.94, "speaker": "Agente" },
          { "word": "gracias", "start": 0.90, "end": 1.15, "score": 0.98, "speaker": "Agente" }
        ]
      },
      {
        "start": 3.50,
        "end": 6.10,
        "text": "Buenas tardes, necesito ayuda con mi cuenta.",
        "speaker": "Cliente",
        "words": [
          { "word": "Buenas", "start": 3.50, "end": 3.80, "score": 0.96, "speaker": "Cliente" }
        ]
      }
    ]
  }
  ```

- **Respuestas de Error:**
  - `400 Bad Request`: El archivo de audio subido está vacío (`0 bytes`).
  - `401 Unauthorized`: Cabecera `X-Api-Key` ausente o inválida.
  - `500 Internal Server Error`: Error durante la decodificación del audio o inferencia en GPU.

---

## Integración con Cliente Node.js

Ejemplo usando `fetch` y `FormData` nativos de Node.js con soporte de reintentos y cancelación:

```javascript
const fileBuffer = await fs.promises.readFile(audioPath);
const formData = new FormData();
formData.append('file', new Blob([fileBuffer]), path.basename(audioPath));
formData.append('language', language || 'es');
formData.append('speaker00', speaker00?.trim() || 'SPEAKER_00');
formData.append('speaker01', speaker01?.trim() || 'SPEAKER_01');

const response = await fetch(process.env.SPARK_WHISPER_URL, {
  method: 'POST',
  headers: {
    'X-API-Key': process.env.SPARK_API_KEY,
    'Connection': 'close'
  },
  body: formData,
  signal: AbortSignal.any([abortController.signal, AbortSignal.timeout(300000)])
});

const result = await response.json();
```

---

## Decisiones Técnicas y Parches

1. **Convivencia Dual de cuDNN 8 y cuDNN 9 (`Dockerfile`):**
   - La imagen base `pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime` incluye **cuDNN 9**, pero `ctranslate2` (motor subyacente de `faster-whisper` / `whisperx`) requiere **cuDNN 8** (`libcudnn_ops_infer.so.8`).
   - Se instala `nvidia-cudnn-cu12<9` en la ruta aislada `/opt/cudnn8` y se antepone en `LD_LIBRARY_PATH` para que ambas versiones convivan sin conflictos.
2. **Parche `weights_only` para PyTorch 2.6+ (`main.py`):**
   - PyTorch 2.6+ establece `torch.load(..., weights_only=True)` por defecto, lo que impide cargar checkpoints antiguos de WhisperX y Pyannote. `lifespan` aplica un parche temporal con `weights_only=False` durante la carga inicial y restaura la función original en un bloque `finally`.
3. **Traducción de `use_auth_token` en Hugging Face (`main.py`):**
   - `pyannote.audio==3.3.2` envía el argumento obsoleto `use_auth_token` a `hf_hub_download`, eliminado en versiones recientes de `huggingface_hub`. Un wrapper temporal lo traduce a `token` durante el arranque.
4. **Memoria Compartida (`shm_size: '8gb'`) y Fragmentación VRAM:**
   - Evita errores de memoria compartida (`/dev/shm`) en operaciones multimodelo de PyTorch y configura `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` para evitar fragmentación de VRAM ante audios de duración variable.
5. **Worker Único de Uvicorn:**
   - Se ejecuta con un solo worker (`uvicorn main:app --host 0.0.0.0 --port 8000`) para no duplicar modelos pesados en la VRAM de la GPU.

---

## Escalado a NVIDIA DGX Spark

Al migrar a un **NVIDIA DGX Spark (128 GB de Memoria Unificada / arquitectura Grace Blackwell ARM64)**:

1. **Arquitectura:** Tanto la imagen base de PyTorch con CUDA 12.8 como `ffmpeg` soportan de forma nativa `linux/arm64`. Solo es necesario recompilar la imagen directamente en el equipo Spark (`docker compose up --build -d`).
2. **Actualizar `.env` para Máxima Precisión y Velocidad:**
   ```env
   WHISPER_MODEL=large-v3
   WHISPER_COMPUTE=float16
   WHISPER_BATCH_SIZE=16
   ```
3. **Tiempo de Cortesía en Healthcheck:** Mantener `start_period: 300s` (o `500s`) en `docker-compose.yml` para que la descarga inicial de modelos (`~3.5 GB` para `large-v3` + alineación + Pyannote) finalice sin marcar falsos estados `unhealthy`.
