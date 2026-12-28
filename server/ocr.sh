#!/usr/bin/env bash
# Startet GLM-OCR (Text aus Seitenbildern) auf 127.0.0.1:8010 und wartet, bis es bereit ist.
#   ./ocr.sh
#   MEM=0.5 SEQS=256 TOKENS=65536 APIS=6 ./ocr.sh   allein auf der Karte: fuer viele Seiten auf einmal
# Seiten mit 130 dpi schicken, Aufforderung "Text Recognition:". Tabellen brauchen die Layout-Erkennung davor, siehe REZEPTE.md.
set -euo pipefail
cd "$(dirname "$0")"
source config.sh

MEM=${MEM:-$OCR_MEM}
SEQS=${SEQS:-64}
TOKENS=${TOKENS:-16384}
label="mem$MEM-seqs$SEQS-tokens$TOKENS-apis${APIS:-2}${MPS:+-mps$MPS}"
if is_running ocr 8010 "$label"; then
  echo "GLM-OCR laeuft schon"
  exit 0
fi

set_vllm_env
fetch_model glm-ocr
docker rm -f ocr >/dev/null 2>&1 || true
docker run -d --name ocr "${DOCKER_LOG[@]}" --label variant="$label" --gpus all --ipc=host -p 127.0.0.1:8010:8000 \
  -v "$MODELS":/models:ro -v "$CACHE":/cache "${vllm_env[@]}" "$IMAGE" \
  /models/glm-ocr --served-model-name glm-ocr --max-model-len 16384 \
  --limit-mm-per-prompt '{"image":1}' --mm-processor-cache-gb 0 --no-enable-prefix-caching \
  --max-num-seqs "$SEQS" --max-num-batched-tokens "$TOKENS" \
  --api-server-count "${APIS:-2}" --gpu-memory-utilization "$MEM" >/dev/null
wait_ready ocr 8010
echo "GLM-OCR bereit"
