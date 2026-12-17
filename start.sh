#!/usr/bin/env bash
# Serve NVIDIA Nemotron 3.5 Decision 8B (NVFP4) with vLLM on one NVIDIA DGX Spark.
# Usage: ./start.sh        Env (all optional):
#   PORT=8010              port on this machine
#   BIND=127.0.0.1         address to listen on (0.0.0.0 opens it to your network; there is no API key)
#   MODEL_DIR=~/models/hf/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4   where the weights are (downloaded if missing)
#   MAX_TOKENS=32768       longest input per read, plus one (up to 131073)
#   GPU_FRACTION=0.25      share of the Spark's unified memory vLLM may take
#   BATCH_INVARIANT=1      same scores whatever else is in the batch (0 = a little faster)
set -euo pipefail
REPO=nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4
IMAGE=${IMAGE:-vllm/vllm-openai:nemotron-3.5-decision-8b}
NAME=${NAME:-nemotron-decision}
PORT=${PORT:-8010}
BIND=${BIND:-127.0.0.1}
MODEL_DIR=${MODEL_DIR:-$HOME/models/hf/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4}
MAX_TOKENS=${MAX_TOKENS:-32768}
GPU_FRACTION=${GPU_FRACTION:-0.25}
BATCH_INVARIANT=${BATCH_INVARIANT:-1}

if docker ps -a --format '{{.Names}}' | grep -qxF "$NAME"; then
  echo "A container named $NAME already exists. Run ./stop.sh first." >&2; exit 1
fi
if [[ ! -f "$MODEL_DIR/model.safetensors" ]]; then
  echo "[1/3] Downloading $REPO (7.1 GB) to $MODEL_DIR"
  command -v hf >/dev/null || { echo "The 'hf' command is missing: pip install -U huggingface_hub" >&2; exit 1; }
  hf download "$REPO" --local-dir "$MODEL_DIR"
else
  echo "[1/3] Weights found in $MODEL_DIR"
fi
echo "[2/3] Starting $NAME from $IMAGE"
docker run -d --name "$NAME" --gpus all --shm-size=1g -p "$BIND:$PORT:8000" \
  -v "$MODEL_DIR:/model:ro" -e VLLM_BATCH_INVARIANT="$BATCH_INVARIANT" \
  "$IMAGE" /model --served-model-name "$REPO" --host 0.0.0.0 --port 8000 \
  --max-model-len "$MAX_TOKENS" --max-num-batched-tokens "$MAX_TOKENS" \
  --gpu-memory-utilization "$GPU_FRACTION" >/dev/null
echo "[3/3] Waiting for the server (about 90 seconds)"
host=$BIND; [[ "$BIND" == 0.0.0.0 ]] && host=127.0.0.1
for _ in $(seq 1 120); do
  if curl -sf --max-time 2 "http://$host:$PORT/health" >/dev/null; then
    echo "Ready: http://$host:$PORT/v1/systemone   (model: $REPO)"
    echo "Logs:  docker logs -f $NAME      Stop: ./stop.sh"
    exit 0
  fi
  [[ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" == true ]] ||
    { echo "The server stopped while loading. Last lines of its log:" >&2; docker logs --tail 30 "$NAME" >&2; exit 1; }
  sleep 5
done
echo "The server did not answer in 10 minutes. See: docker logs $NAME" >&2; exit 1
