import os
import gc
import shutil
import tempfile
import threading
from contextlib import asynccontextmanager

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import anyio
import torch
import pandas as pd
import whisperx
import huggingface_hub
import pyannote.audio.core.pipeline as pyannote_pipeline
import pyannote.audio.core.model as pyannote_model
from pyannote.audio import Pipeline
from fastapi import FastAPI, UploadFile, File, Header, HTTPException, Depends, Request

models = {}
gpu_lock = threading.Lock()

API_SECRET_KEY = os.getenv("API_SECRET_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")
DEVICE = os.getenv("WHISPER_DEVICE", "cuda")
MODEL_NAME = os.getenv("WHISPER_MODEL", "medium")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE", "float16")
LANGUAGE = os.getenv("WHISPER_LANGUAGE", "es")
BATCH_SIZE = int(os.getenv("WHISPER_BATCH_SIZE", "4"))

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Parche 1: PyTorch 2.6+ (weights_only=False para checkpoints de WhisperX y Pyannote)
    _original_torch_load = torch.load
    def _patched_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _original_torch_load(*args, **kwargs)

    # Parche 2: Compatibilidad de use_auth_token en huggingface_hub moderno
    _orig_hf_download = huggingface_hub.hf_hub_download
    def _patched_hf_download(*args, **kwargs):
        if "use_auth_token" in kwargs:
            token_val = kwargs.pop("use_auth_token")
            if token_val is not None:
                kwargs.setdefault("token", token_val)
        return _orig_hf_download(*args, **kwargs)

    try:
        torch.load = _patched_torch_load
        huggingface_hub.hf_hub_download = _patched_hf_download
        pyannote_pipeline.hf_hub_download = _patched_hf_download
        pyannote_model.hf_hub_download = _patched_hf_download

        print(f"Cargando WhisperX ({MODEL_NAME}) en {DEVICE}...", flush=True)
        models["whisper"] = whisperx.load_model(
            MODEL_NAME,
            DEVICE,
            compute_type=COMPUTE_TYPE,
            language=LANGUAGE,
        )

        print(f"Cargando modelo de alineación ({LANGUAGE})...", flush=True)
        align_model, align_metadata = whisperx.load_align_model(
            language_code=LANGUAGE,
            device=DEVICE
        )
        models["align_model"] = align_model
        models["align_metadata"] = align_metadata

        if HF_TOKEN and HF_TOKEN != "YOUR_HUGGING_FACE_TOKEN":
            print("Cargando pipeline de diarización (Pyannote 3.1)...", flush=True)
            diarize_model = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=HF_TOKEN
            )
            if DEVICE == "cuda":
                diarize_model.to(torch.device("cuda"))
            models["diarize"] = diarize_model
        else:
            print("AVISO: HF_TOKEN no configurado. Se omitirá la diarización.", flush=True)

    finally:
        torch.load = _original_torch_load
        huggingface_hub.hf_hub_download = _orig_hf_download
        pyannote_pipeline.hf_hub_download = _orig_hf_download
        pyannote_model.hf_hub_download = _orig_hf_download

    print("Todos los modelos están listos en VRAM.", flush=True)
    yield
    models.clear()
    gc.collect()
    if DEVICE == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

app = FastAPI(lifespan=lifespan)

def verify_api_key(x_api_key: str = Header(None)):
    if API_SECRET_KEY and x_api_key != API_SECRET_KEY:
        raise HTTPException(status_code=401, detail="API Key inválida")

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "device": DEVICE,
        "model": MODEL_NAME,
        "diarization_enabled": "diarize" in models
    }

@app.post("/transcribe", dependencies=[Depends(verify_api_key)])
async def transcribe_audio(request: Request, file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
        temp_path = temp_audio.name

    def _save_upload():
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

    def _run_pipeline():
        with gpu_lock:
            audio = whisperx.load_audio(temp_path)
            result = models["whisper"].transcribe(
                audio,
                batch_size=BATCH_SIZE,
                language=LANGUAGE
            )
            return audio, result

    def _run_align_and_diarize(audio, result):
        with gpu_lock:
            result = whisperx.align(
                result["segments"],
                models["align_model"],
                models["align_metadata"],
                audio,
                DEVICE,
                return_char_alignments=False,
            )

            if "diarize" in models:
                waveform = torch.from_numpy(audio).unsqueeze(0)
                audio_input = {"waveform": waveform, "sample_rate": 16000}
                diarize_output = models["diarize"](audio_input)

                annotation = (
                    diarize_output.speaker_diarization
                    if hasattr(diarize_output, "speaker_diarization")
                    else diarize_output
                )

                records = [
                    {"start": segment.start, "end": segment.end, "speaker": speaker}
                    for segment, _, speaker in annotation.itertracks(yield_label=True)
                ]
                diarize_df = pd.DataFrame(records)

                if not diarize_df.empty:
                    result = whisperx.assign_word_speakers(diarize_df, result)
            return result

    try:
        await anyio.to_thread.run_sync(_save_upload)

        if os.path.getsize(temp_path) == 0:
            raise HTTPException(status_code=400, detail="El archivo de audio está vacío")

        # Paso 1: Transcripción
        audio, result = await anyio.to_thread.run_sync(_run_pipeline)

        # Comprobar si Node.js abortó la petición antes de diarizar
        if await request.is_disconnected():
            return {"aborted": True}

        # Paso 2: Alineación y Diarización
        result = await anyio.to_thread.run_sync(_run_align_and_diarize, audio, result)

        return {
            "language": LANGUAGE,
            "segments": result["segments"]
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error procesando audio: {str(e)}")
    finally:
        await file.close()
        if os.path.exists(temp_path):
            os.remove(temp_path)
        gc.collect()
        if DEVICE == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

