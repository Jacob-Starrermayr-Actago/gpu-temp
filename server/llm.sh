#!/usr/bin/env bash
# Startet Gemma 4 26B-A4B (MoE) auf 127.0.0.1:8020 und wartet, bis es bereit ist. Gedacht fuer das Anreichern von Texten (enrich.py).
#   ./llm.sh                               neben allen anderen Diensten: wenig Speicher, kleine Haeppchen, damit die Suche nicht wartet
#   MEM=0.55 SEQS=256 TOKENS=16384 ./llm.sh   fast allein auf der Karte: fuer viele Dokumente auf einmal
set -euo pipefail
cd "$(dirname "$0")"
source config.sh

MEM=${MEM:-$LLM_MEM}
SEQS=${SEQS:-64}
TOKENS=${TOKENS:-8192}
label="mem$MEM-seqs$SEQS-tokens$TOKENS${MPS:+-mps$MPS}"
if is_running llm 8020 "$label"; then
  echo "Gemma laeuft schon"
  exit 0
fi

set_vllm_env
fetch_model gemma4
docker rm -f llm >/dev/null 2>&1 || true
# Prefix-Cache an: Bei Abschnitten desselben Dokuments steht das Dokument vorn und wird nur einmal gerechnet.
docker run -d --name llm "${DOCKER_LOG[@]}" --label variant="$label" --gpus all --ipc=host -p 127.0.0.1:8020:8000 \
  -v "$MODELS":/models:ro -v "$CACHE":/cache "${vllm_env[@]}" "$IMAGE" \
  /models/gemma4 --served-model-name llm --max-model-len 16384 \
  --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' \
  --max-num-seqs "$SEQS" --max-num-batched-tokens "$TOKENS" --enable-prefix-caching \
  --api-server-count 2 --gpu-memory-utilization "$MEM" >/dev/null
wait_ready llm 8020
check_nvfp4_kernel llm
echo "Gemma bereit"
