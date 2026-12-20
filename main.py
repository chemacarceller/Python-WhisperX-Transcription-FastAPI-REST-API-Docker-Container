# --- 1. Standard Python libraries ---
import gc
import os
import shutil
import tempfile
import threading
from contextlib import asynccontextmanager

# --- 2. Third-party libraries (AI, processing, and web server) ---
import anyio
import huggingface_hub
import pandas as pd
import pyannote.audio.core.model as pyannote_model
import pyannote.audio.core.pipeline as pyannote_pipeline
import torch
import whisperx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from pyannote.audio import Pipeline

# Configure the CUDA memory manager to prevent VRAM fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# --- 3. Global state and concurrency control ---
# In-memory dictionary where models loaded upon server startup will be stored
models = {}

# Lock to ensure that only one request uses the GPU at a time and to prevent Out Of Memory errors
gpu_lock = threading.Lock()

# --- 4. Configuration variables (read from the environment / docker-compose) ---
API_SECRET_KEY = os.getenv("API_SECRET_KEY")            # Security key for authenticating requests
HF_TOKEN = os.getenv("HF_TOKEN")                        # Hugging Face token for downloading Pyannote models
DEVICE = os.getenv("WHISPER_DEVICE", "cuda")            # Execution device ("cuda" for GPU or "cpu")
MODEL_NAME = os.getenv("WHISPER_MODEL", "medium")       # Whisper model to load (e.g., medium, large-v3)
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE", "float16")  # GPU precision ("float16" or "int8")
DEFAULT_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "es")  # Default language if not specified in the request
BATCH_SIZE = int(os.getenv("WHISPER_BATCH_SIZE", "4"))  # Batch size (increase to 16 on DGX Spark)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifecycle manager:
    - Everything before 'yield' is executed ONCE when the server starts up.
    - Everything after 'yield' is executed when the server shuts down, in order to free up VRAM.
    """

    # --- PATCH 1: Compatibility with PyTorch 2.6+ ---
    # PyTorch 2.6+ has changed the default to 'weights_only=True' for security reasons, 
    # which breaks the loading of older WhisperX and Pyannote models. 
    # We are temporarily forcing 'weights_only=False'.
    _original_torch_load = torch.load
    def _patched_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _original_torch_load(*args, **kwargs)

    # --- PATCH 2: Compatibility with modern huggingface_hub ---
    # Pyannote 3.3.2 passes the deprecated 'use_auth_token' argument, but newer versions of
    # huggingface_hub only accept 'token'. This patch automatically translates the parameter.
    _orig_hf_download = huggingface_hub.hf_hub_download
    def _patched_hf_download(*args, **kwargs):
        if "use_auth_token" in kwargs:
            token_val = kwargs.pop("use_auth_token")
            if token_val is not None:
                kwargs.setdefault("token", token_val)
        return _orig_hf_download(*args, **kwargs)

    try:
        # We apply both patches before downloading/loading the models
        torch.load = _patched_torch_load
        huggingface_hub.hf_hub_download = _patched_hf_download
        pyannote_pipeline.hf_hub_download = _patched_hf_download
        pyannote_model.hf_hub_download = _patched_hf_download

        # 1. Load the main transcription model (WhisperX)
        # We do not specify 'language' here, so that the model remains multilingual and accepts the language on a per-request basis
        print(f"Loading WhisperX ({MODEL_NAME}) in {DEVICE}...", flush=True)
        models["whisper"] = whisperx.load_model(
            MODEL_NAME,
            DEVICE,
            compute_type=COMPUTE_TYPE,
        )

        # 2. Preload the alignment model for the default language (e.g., "es")
        # We use a per-language dictionary to allow for dynamic caching of other languages ​​if they are requested
        print(f"Loading default alignment model ({DEFAULT_LANGUAGE})...", flush=True)
        models["align"] = {}
        align_model, align_metadata = whisperx.load_align_model(
            language_code=DEFAULT_LANGUAGE,
            device=DEVICE
        )
        models["align"][DEFAULT_LANGUAGE] = (align_model, align_metadata)

        # 3. Load diarization model (speaker identification) if a Hugging Face token is provided
        if HF_TOKEN and HF_TOKEN != "YOUR_HUGGING_FACE_TOKEN":
            print("Loading diarization pipeline (Pyannote 3.1)...", flush=True)
            diarize_model = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=HF_TOKEN
            )
            if DEVICE == "cuda":
                diarize_model.to(torch.device("cuda"))
            models["diarize"] = diarize_model
        else:
            print("NOTICE: HF_TOKEN not set. Diarization will be skipped.", flush=True)

    finally:
        # We restore the original PyTorch and Hugging Face functions so as not to affect the rest of the code
        torch.load = _original_torch_load
        huggingface_hub.hf_hub_download = _orig_hf_download
        pyannote_pipeline.hf_hub_download = _orig_hf_download
        pyannote_model.hf_hub_download = _orig_hf_download

    print("All models are ready in VRAM.", flush=True)
    
   # Here, the server remains running and ready to receive HTTP requests
    yield

    # --- CLEANUP UPON SERVER SHUTDOWN ---
    models.clear()
    gc.collect()
    if DEVICE == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

# Initialization of the FastAPI application linked to the aforementioned lifecycle
app = FastAPI(lifespan=lifespan)



# --- 5. Security and Monitoring Endpoints ---
def verify_api_key(x_api_key: str = Header(None)):
    """
    Security dependency for protecting private endpoints.
    - Looks for the 'X-Api-Key' HTTP header in the incoming request.
    - If API_SECRET_KEY is configured in the environment, it requires an exact match;
      otherwise, it rejects the request with a 401 (Unauthorized) error.
        - IMPORTANT: If API_SECRET_KEY is undefined or empty on the server,
      this validation is skipped, leaving the API open and requiring no password.
    """


    if API_SECRET_KEY and x_api_key != API_SECRET_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")



@app.get("/health")
def health_check():
    """
    Healthcheck endpoint.
    - Periodically polled by Docker Compose (see docker-compose.yml) to determine
      whether the FastAPI server has started and loaded the models onto the GPU.
    - Returns the device in use (cuda/cpu), the active model, and the readiness status of Pyannote.
    """


    return {
        "status": "ok",
        "device": DEVICE,
        "model": MODEL_NAME,
        "diarization_enabled": "diarize" in models
    }



@app.post("/transcribe", dependencies=[Depends(verify_api_key)])
async def transcribe_audio(
    request: Request,
    file: UploadFile = File(...),              # 1st parameter: Uploaded audio file
    language: str = Form(DEFAULT_LANGUAGE),    # 2nd parameter: Selected language ("es", "en", "de", "fr")
    speaker00: str = Form("SPEAKER_00"),       # 3rd parameter: Name for the first speaker (matches Node.js)
    speaker01: str = Form("SPEAKER_01"),       # 4th parameter: Name for the second speaker (matches Node.js)
):
    """
    Main endpoint for transcription and diarization.
    Receives audio and metadata via multipart/form-data from Node.js,
    executes the pipeline in background threads to avoid blocking FastAPI,
    and clears VRAM upon completion.
    """
    # We normalize the received parameters, in case they contain spaces or are empty
    target_language = language.strip().lower() if language and language.strip() else DEFAULT_LANGUAGE
    name_speaker_00 = speaker00.strip() if speaker00 and speaker00.strip() else "SPEAKER_00"
    name_speaker_01 = speaker01.strip() if speaker01 and speaker01.strip() else "SPEAKER_01"

    # We create a temporary file on disk, preserving the original extension (.mp3, .wav, .ogg, .m4a)
    suffix = os.path.splitext(file.filename)[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
        temp_path = temp_audio.name

    def _save_upload():
        """Saves the received audio stream to a temporary file on disk."""
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

    def _run_pipeline():
        """Step 1: Load the audio at 16kHz and run the base transcription using WhisperX on a GPU."""
        with gpu_lock:
            audio = whisperx.load_audio(temp_path)
            result = models["whisper"].transcribe(
                audio,
                batch_size=BATCH_SIZE,
                language=target_language
            )
            return audio, result

    def _run_align_and_diarize(audio, result):
        """Step 2: Align the word-level timestamps and assign the speakers."""
        with gpu_lock:
            # If the requested language is not in the cache, we load its alignment model and save it
            if target_language not in models["align"]:
                print(f"Loading dynamic alignment model for '{target_language}'...", flush=True)
                align_m, align_meta = whisperx.load_align_model(
                    language_code=target_language,
                    device=DEVICE
                )
                models["align"][target_language] = (align_m, align_meta)

            align_model, align_metadata = models["align"][target_language]

            # Precise word-level timing alignment
            result = whisperx.align(
                result["segments"],
                align_model,
                align_metadata,
                audio,
                DEVICE,
                return_char_alignments=False,
            )

            # Diarization (speaker separation) if Pyannote is active
            if "diarize" in models:
                # Pyannote requires a tensor with shape (channels, samples) at 16000 Hz
                waveform = torch.from_numpy(audio).unsqueeze(0)
                audio_input = {"waveform": waveform, "sample_rate": 16000}
                diarize_output = models["diarize"](audio_input)

                # Compatibility between Pyannote versions for extracting annotations
                annotation = (
                    diarize_output.speaker_diarization
                    if hasattr(diarize_output, "speaker_diarization")
                    else diarize_output
                )

                # We convert each speaker's segments into a Pandas DataFrame for WhisperX
                records = [
                    {"start": segment.start, "end": segment.end, "speaker": speaker}
                    for segment, _, speaker in annotation.itertracks(yield_label=True)
                ]
                diarize_df = pd.DataFrame(records)

                if not diarize_df.empty:
                    result = whisperx.assign_word_speakers(diarize_df, result)

                    # Detect speakers in exact chronological order of appearance in the audio
                    ordered_speakers = []
                    for seg in result["segments"]:
                        spk = seg.get("speaker")
                        if spk and spk not in ordered_speakers:
                            ordered_speakers.append(spk)

                    # Map the 1st speaker who talks to speaker00, and the 2nd to speaker01
                    speaker_map = {}
                    if len(ordered_speakers) >= 1:
                        speaker_map[ordered_speakers[0]] = name_speaker_00
                    if len(ordered_speakers) >= 2:
                        speaker_map[ordered_speakers[1]] = name_speaker_01

                    for seg in result["segments"]:
                        if "speaker" in seg:
                            seg["speaker"] = speaker_map.get(seg["speaker"], seg["speaker"])
                        # Also update speaker labels at the individual word level
                        for word in seg.get("words", []):
                            if "speaker" in word:
                                word["speaker"] = speaker_map.get(word["speaker"], word["speaker"])


            return result

    try:
        # We save the file in a separate thread so as not to block the event loop
        await anyio.to_thread.run_sync(_save_upload)

        if os.path.getsize(temp_path) == 0:
            raise HTTPException(status_code=400, detail="The audio file is empty")

        # Step 1: Transcription
        audio, result = await anyio.to_thread.run_sync(_run_pipeline)

        # Check if Node.js aborted the request before diarizing
        if await request.is_disconnected():
            return {"aborted": True}

        # Step 2: Alignment and Diarization
        result = await anyio.to_thread.run_sync(_run_align_and_diarize, audio, result)

        return {
            "language": target_language,
            "segments": result["segments"]
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing audio: {str(e)}")
    finally:
        # Mandatory cleanup: close stream, delete temporary audio, and free up GPU memory
        await file.close()
        if os.path.exists(temp_path):
            os.remove(temp_path)
        gc.collect()
        if DEVICE == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

