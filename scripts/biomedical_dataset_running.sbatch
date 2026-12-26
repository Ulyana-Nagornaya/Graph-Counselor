#!/bin/bash
#SBATCH --job-name=gc-qwen7b-full
#SBATCH --partition=rocky
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=v100:1
#SBATCH --time=12:00:00
#SBATCH --output=/home/%u/graph_rag/Graph-Counselor/test-results/slurm-%j.out
#SBATCH --error=/home/%u/graph_rag/Graph-Counselor/test-results/slurm-%j.err

# Override the partition and walltime at submission if needed for your allocation.
set -euo pipefail

module purge
module load python

REPO="$HOME/graph_rag/Graph-Counselor"
PROJECT="$REPO/Graph-Counselor"
CODE="$PROJECT/code"
CHUNK_START="${CHUNK_START:-0}"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
CHUNK_END=$((CHUNK_START + CHUNK_SIZE))
RESULT_DIR="$REPO/test-results/qwen7b-biomedical-plan-reflect-${CHUNK_START}-${CHUNK_END}-${SLURM_JOB_ID}"
WORKSPACE="/scratch/ws/${USER}-graph_counselor"
DATA_PATH="$WORKSPACE/biomedical"
GRAPH_PATH="/home/vvpozdnyakov/graph_rag/graph.json"
MODEL_PATH="$WORKSPACE/models/Qwen2.5-7B-Instruct"
EMBEDDER_PATH="$WORKSPACE/models/all-mpnet-base-v2"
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

"$PY" -m pip -V
"$PY" -c 'import vllm; print("vLLM:", vllm.__version__)' || {
    echo "Importing vLLM failed in $PY; inspect the traceback above for missing packages or runtime libraries." >&2
    exit 1
}
"$PY" - <<'PY'
import importlib
import sys

required = (
    "torch", "vllm", "huggingface_hub", "filelock", "yaml", "pkg_resources",
    "transformers", "sentence_transformers", "faiss", "jsonlines",
    "langchain", "langchain_community", "langchain_core", "openai", "requests",
    "qianfan", "tiktoken", "IPython", "tqdm",
)
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except ImportError:
        missing.append(name)
if missing:
    raise SystemExit("Missing required imports: " + ", ".join(missing))

import torch
print("Python:", sys.executable)
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in this Slurm allocation.")
gpu_count = torch.cuda.device_count()
print("Visible GPU(s):", gpu_count)
if gpu_count != 1:
    raise SystemExit(f"Expected exactly one visible GPU, found {gpu_count}.")
print("GPU 0:", torch.cuda.get_device_name(0))
PY

for required_path in "$CODE/run.py" "$GRAPH_PATH" "$DATA_PATH/data.json" "$MODEL_PATH" "$EMBEDDER_PATH"; do
    if [[ ! -e "$required_path" ]]; then
        echo "Required input path does not exist: $required_path" >&2
        exit 1
    fi
done

EXPECTED_ROWS=270
if [[ "$CHUNK_START" -lt 0 || "$CHUNK_SIZE" -lt 1 || "$CHUNK_END" -gt "$EXPECTED_ROWS" ]]; then
    echo "Invalid chunk range: start=$CHUNK_START size=$CHUNK_SIZE dataset_rows=$EXPECTED_ROWS" >&2
    exit 1
fi
"$PY" - "$GRAPH_PATH" "$DATA_PATH/data.json" "$EXPECTED_ROWS" <<'PY'
import json
import sys

graph_path, data_path, expected_rows = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(graph_path, encoding="utf-8") as graph_file:
    json.load(graph_file)

row_count = 0
with open(data_path, encoding="utf-8") as data_file:
    for line_number, line in enumerate(data_file, start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not all(key in item for key in ("qid", "question", "answer")):
            raise SystemExit(f"Invalid biomedical row at line {line_number}.")
        row_count += 1

if row_count != expected_rows:
    raise SystemExit(
        f"Expected the full biomedical dataset ({expected_rows} rows), "
        f"found {row_count} in {data_path}."
    )
print(f"Graph JSON parsed; full biomedical dataset validated: {row_count} rows.")
PY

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
    --max-model-len 32768 \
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
    if curl --silent --fail "$VLLM_URL/models" >/dev/null; then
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

cd "$CODE"
"$PY" -u run.py \
    --dataset biomedical \
    --path "$DATA_PATH" \
    --graph_path "$GRAPH_PATH" \
    --save_file "$RESULT_DIR/answers.jsonl" \
    --save_file_first "$RESULT_DIR/answers-first-pass.jsonl" \
    --start_index "$CHUNK_START" \
    --max_examples "$CHUNK_SIZE" \
    --llm_version "$MODEL_PATH" \
    --reflect_version Qwen2.5-7B-Instruct \
    --eval_llm_version Qwen2.5-7B-Instruct \
    --embedder_name "$EMBEDDER_PATH" \
    --llm_way vllm \
    --compound_strategy plan_compound \
    --reflexion_strategy Reflexion \
    --judge_correct llm \
    --max_reflect 1 \
    --max_steps 10 \
    --reflect_prompt multiple \
    --api_url "$VLLM_URL/completions" \
    --api_url2 "$VLLM_URL/completions" \
    --api_url3 "$VLLM_URL/completions"
