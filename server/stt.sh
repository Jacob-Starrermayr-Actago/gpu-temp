#!/usr/bin/env bash
# Startet Sprache zu Text auf 127.0.0.1:8030 (/v1/audio/transcriptions wie bei OpenAI) und wartet, bis es bereit ist.
#   ./stt.sh           Cohere Transcribe 2.0
#   ./stt.sh whisper   Whisper large-v3, zum Vergleich
# Immer language=de mitschicken. Zeitstempel je Wort: response_format=verbose_json und timestamp_granularities[]=word.
set -euo pipefail
cd "$(dirname "$0")"
source config.sh

variant=${1:-cohere}
MEM=${MEM:-$STT_MEM}
case "$variant" in
  # Der Code fuer das Modell liegt bei den Gewichten, die Revision in config.sh haelt beides fest.
  cohere) runner=1; extra=(--trust-remote-code --max-num-seqs 256 --max-num-batched-tokens 16384) ;;
  whisper) runner=0; extra=(--max-num-seqs 128) ;;
  *) echo "Unbekanntes Modell: $variant"; exit 1 ;;
esac
label="$variant-mem$MEM${MPS:+-mps$MPS}"
if is_running stt 8030 "$label"; then
  echo "$variant laeuft schon"
  exit 0
fi

set_vllm_env
fetch_model "stt-$variant"
docker image inspect "$STT_IMAGE" >/dev/null 2>&1 || { echo "Lade Image ..."; docker pull -q "$STT_IMAGE"; }
docker rm -f stt >/dev/null 2>&1 || true
# Die drei VLLM_MAX_AUDIO-Grenzen erlauben Aufnahmen von einer Stunde am Stueck. Ab Werk ist frueher Schluss.
docker run -d --name stt "${DOCKER_LOG[@]}" --label variant="$label" --gpus all --ipc=host --network host \
  -v "$MODELS":/models:ro -v "$CACHE":/cache "${vllm_env[@]}" -e VLLM_BATCH_INVARIANT=0 \
  -e VLLM_CACHE_ROOT=/cache/vllm-stt -e VLLM_USE_V2_MODEL_RUNNER=$runner -e VLLM_MAX_AUDIO_PREPROCESS_WORKERS=3 \
  -e VLLM_MAX_AUDIO_DECODE_DURATION_S=4000 -e VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=700 -e VLLM_MAX_AUDIO_DECODE_BYTES=536870912 \
  "$STT_IMAGE" "/models/stt-$variant" --served-model-name stt --host 127.0.0.1 --port 8030 \
  --gpu-memory-utilization "$MEM" "${extra[@]}" >/dev/null
wait_ready stt 8030
echo "$variant bereit"
