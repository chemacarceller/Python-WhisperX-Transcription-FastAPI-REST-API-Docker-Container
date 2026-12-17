FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    LD_LIBRARY_PATH=/opt/conda/lib/python3.11/site-packages/nvidia/cudnn/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip list --format=freeze | grep -E "^(torch|torchaudio|torchvision|nvidia-cudnn-cu12)==" > /tmp/torch-constraints.txt

COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=100 --retries 15 -c /tmp/torch-constraints.txt -r requirements.txt

RUN pip uninstall -y brotli && \
    pip install --no-cache-dir --default-timeout=100 --retries 15 "brotli>=1.1.0" matplotlib

RUN pip install --no-cache-dir --default-timeout=100 --retries 15 --target=/opt/cudnn8 "nvidia-cudnn-cu12<9"

ENV LD_LIBRARY_PATH=/opt/cudnn8/nvidia/cudnn/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cudnn/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}

COPY main.py .
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]




