#!/bin/sh
set -eu

MODEL_DIR="${MODEL_BASE_DIR:-/workspace/models/qwen2.5-1.5b-instruct}"
ADAPTER_DIR="${MODEL_ADAPTER_DIR:-/workspace/models/lambda-qwen-1.5b-lora}"
DATASET="${DATASET_PATH:-/workspace/lambda_dataset.json}"

if [ "${1:-api}" = "train" ] || { [ "${1:-api}" = "api" ] && [ ! -f "$ADAPTER_DIR/adapter_config.json" ]; }; then
    mkdir -p "$MODEL_DIR" "$ADAPTER_DIR"
    BASE_MODEL="${MODEL_BASE_ID:-Qwen/Qwen2.5-1.5B-Instruct}"
    if [ ! -f "$MODEL_DIR/config.json" ]; then
        echo "Baixando modelo base $BASE_MODEL..."
        python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; m=AutoModelForCausalLM.from_pretrained('$BASE_MODEL'); t=AutoTokenizer.from_pretrained('$BASE_MODEL'); m.save_pretrained('$MODEL_DIR'); t.save_pretrained('$MODEL_DIR')"
    fi
    python /workspace/train_lora.py \
        --base-model-dir "$MODEL_DIR" \
        --dataset "$DATASET" \
        --output-dir "$ADAPTER_DIR" \
        --epochs "${TRAIN_EPOCHS:-1}" \
        --max-seq-length "${TRAIN_MAX_SEQ_LENGTH:-512}"
    [ "${1:-api}" = "train" ] && exit 0
fi

exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
