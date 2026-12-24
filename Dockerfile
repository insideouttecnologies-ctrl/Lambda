FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/.cache/huggingface \
    PYTHONPATH=/workspace:/workspace/api_server

WORKDIR /workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends git build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /workspace/requirements.txt
COPY api_server/requirements.txt /workspace/api_server/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r /workspace/requirements.txt \
    && pip install -r /workspace/api_server/requirements.txt

COPY train_lora.py lambda_dataset.json /workspace/
COPY api_server /workspace/api_server
COPY docker-entrypoint.sh /workspace/docker-entrypoint.sh
RUN chmod +x /workspace/docker-entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["/workspace/docker-entrypoint.sh"]
