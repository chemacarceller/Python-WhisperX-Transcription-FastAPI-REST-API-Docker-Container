# Official PyTorch 2.7 base image with support for CUDA 12.8 and cuDNN 9 (runtime version, lighter than the devel version)
FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

# Environment variables:
# - PYTHONDONTWRITEBYTECODE: Prevents Python from generating unnecessary .pyc files within the container.
# - PYTHONUNBUFFERED: Ensures that Python logs are output to the console in real time, rather than being cached.
# - PYTORCH_CUDA_ALLOC_CONF: Reduces VRAM memory fragmentation on the GPU when processing audio files of varying durations.
# - LD_LIBRARY_PATH: Adds the paths for cuDNN 9 and CUDA, allowing PyTorch to locate the necessary graphics librar
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    LD_LIBRARY_PATH=/opt/conda/lib/python3.11/site-packages/nvidia/cudnn/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}

# Sets the working directory inside the container
WORKDIR /app

# Install operating system dependencies and clear the apt cache to reduce image size:
# - ffmpeg: Essential for decoding and converting audio formats (mp3, wav, ogg, etc.).
# - git: Required if any dependency is installed directly from a GitHub repository.
# - curl: Useful for health checks or downloads within the container.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Save the exact versions of PyTorch and cuDNN from the base image into a constraints file.
# This prevents 'pip install' from overwriting them with incompatible or CPU-only versions when reading requirements.txt.
RUN pip list --format=freeze | grep -E "^(torch|torchaudio|torchvision|nvidia-cudnn-cu12)==" > /tmp/torch-constraints.txt

# Copy the dependencies file and install the packages, respecting PyTorch constraints.
# The timeout and number of retries are increased to account for large packages that may take longer to download.
COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=100 --retries 15 -c /tmp/torch-constraints.txt -r requirements.txt

# Resolve version conflicts involving Brotli (HTTP compression) and ensure that Matplotlib is available.
RUN pip uninstall -y brotli && \
    pip install --no-cache-dir --default-timeout=100 --retries 15 "brotli>=1.1.0" matplotlib

# CRITICAL COMPATIBILITY PATCH:
# PyTorch 2.7 uses cuDNN 9, but transcription engines (such as faster-whisper/ctranslate2) require cuDNN 8.
# cuDNN < 9 is installed in an isolated directory (/opt/cudnn8) so that both versions can coexist without conflicting
RUN pip install --no-cache-dir --default-timeout=100 --retries 15 --target=/opt/cudnn8 "nvidia-cudnn-cu12<9"

# Place the path to cuDNN 8 at the beginning of LD_LIBRARY_PATH so that the audio engines find it first,
# while keeping cuDNN 9 further back so that PyTorch continues to function normally.
ENV LD_LIBRARY_PATH=/opt/cudnn8/nvidia/cudnn/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cudnn/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}

# Copy the main FastAPI application code to the container
COPY main.py .

# Document the port on which the server will listen
EXPOSE 8000

# Startup command: launches the Uvicorn ASGI server, listening on all interfaces (0.0.0.0)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]




