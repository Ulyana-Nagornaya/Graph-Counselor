#!/bin/bash
#SBATCH --job-name=gc-vllm-check
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=00:25:00
#SBATCH --output=/home/%u/graph_rag/Graph-Counselor/test-results/vllm-check-%j.out
#SBATCH --error=/home/%u/graph_rag/Graph-Counselor/test-results/vllm-check-%j.err

set -euo pipefail

module purge
module load python

REPO="$HOME/graph_rag/Graph-Counselor"
CODE="$REPO/Graph-Counselor/code"
RESULT_DIR="$REPO/test-results/vllm-check-${SLURM_JOB_ID}"
WORKSPACE="/scratch/ws/${USER}-graph_counselor"
MODEL_PATH="$WORKSPACE/models/Qwen2.5-7B-Instruct"
PY="$HOME/.conda/envs/graph-counselor-vllm/bin/python"

export PYTHONNOUSERSITE=1
export HF_HOME="$WORKSPACE/hf-cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$RESULT_DIR" "$HF_HOME"

if [[ ! -x "$PY" ]]; then
    echo "Expected Python interpreter is missing or not executable: $PY" >&2
    exit 1
fi
if [[ ! -d "$MODEL_PATH" ]]; then
    echo "Qwen model directory not found: $MODEL_PATH" >&2
    exit 1
fi

"$PY" -m pip -V
"$PY" -m pip check
"$PY" - <<'PY'
import importlib
import sys

modules = (
    "torch",
    "vllm",
    "huggingface_hub",
    "transformers",
    "sentence_transformers",
    "faiss",
    "jsonlines",
    "langchain",
    "langchain_community",
    "langchain_core",
    "openai",
    "requests",
    "qianfan",
    "tiktoken",
    "IPython",
    "tqdm",
    "pkg_resources",
    "filelock",
)
for name in modules:
    importlib.import_module(name)
    print("import OK:", name)

import torch
import vllm

print("Python:", sys.executable)
print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("vLLM:", vllm.__version__)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in this Slurm allocation.")
if torch.cuda.device_count() != 1:
    raise SystemExit(
        f"Expected exactly one visible GPU, found {torch.cuda.device_count()}."
    )
print("GPU:", torch.cuda.get_device_name(0))
PY

cd "$CODE"
"$PY" run.py --help >/dev/null
echo "Graph-Counselor imports OK."

VLLM_PORT=$((20000 + SLURM_JOB_ID % 40000))
VLLM_URL="http://127.0.0.1:$VLLM_PORT/v1"
VLLM_LOG="$RESULT_DIR/vllm-server.log"
"$PY" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name Qwen2.5-7B-Instruct \
    --tensor-parallel-size 1 \
    --dtype half \
    --host 127.0.0.1 \
    --port "$VLLM_PORT" \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.90 \
    > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!

cleanup() {
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
}
trap cleanup EXIT

READY=0
for attempt in $(seq 1 60); do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        cat "$VLLM_LOG"
        echo "vLLM server exited before becoming ready." >&2
        exit 1
    fi
    if curl --silent --show-error --fail "$VLLM_URL/models" >/dev/null; then
        READY=1
        break
    fi
    sleep 5
done
if [[ "$READY" -ne 1 ]]; then
    cat "$VLLM_LOG"
    echo "Timed out waiting for the vLLM server." >&2
    exit 1
fi

VLLM_URL="$VLLM_URL" "$PY" - <<'PY'
import os
import requests

url = os.environ["VLLM_URL"] + "/completions"
response = requests.post(
    url,
    json={
        "model": "Qwen2.5-7B-Instruct",
        "prompt": "Reply with exactly: VLLM_OK",
        "max_tokens": 16,
        "temperature": 0,
    },
    timeout=120,
)
response.raise_for_status()
text = response.json()["choices"][0]["text"].strip()
if not text:
    raise SystemExit("vLLM returned an empty completion.")
print("vLLM completion OK:", repr(text))
PY

echo "Environment, project imports, CUDA, model loading, and vLLM completion all passed."
