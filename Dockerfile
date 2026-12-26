FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKDIR /app

# 1. System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 2. Pin base PyTorch versions so that pip does not overwrite them
RUN pip list --format=freeze | grep -E "^(torch|torchaudio|torchvision|nvidia-cudnn-cu12)==" > /tmp/torch-constraints.txt

# 3. Install app dependencies and patches (brotli / cudnn8)
COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=100 --retries 15 \
    -c /tmp/torch-constraints.txt -r requirements.txt && \
    pip uninstall -y brotli && \
    pip install --no-cache-dir --default-timeout=100 --retries 15 "brotli>=1.1.0" matplotlib && \
    pip install --no-cache-dir --default-timeout=100 --retries 15 --target=/opt/cudnn8 "nvidia-cudnn-cu12<9" && \
    rm -f /tmp/torch-constraints.txt

# 4. Configure shared libraries (dynamically detecting the Conda Python version)
RUN PYTHON_VER=$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')") && \
    echo "/opt/cudnn8/nvidia/cudnn/lib" > /etc/ld.so.conf.d/cudnn8.conf && \
    echo "/opt/conda/lib/python${PYTHON_VER}/site-packages/nvidia/cudnn/lib" >> /etc/ld.so.conf.d/cudnn8.conf && \
    ldconfig

ENV LD_LIBRARY_PATH=/opt/cudnn8/nvidia/cudnn/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}

# 5. Copy application code
COPY main.py .

EXPOSE 8000

# Add a basic health check for Docker / Kubernetes
HEALTHCHECK --interval=30s --timeout=10s --start-period=500s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

