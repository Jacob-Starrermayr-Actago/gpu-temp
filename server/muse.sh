#!/usr/bin/env bash
# Startet Muse Glimmer 1.5 30B (Chat, Bilder, Videos) neben Darkstar auf 127.0.0.1:8001 und wartet, bis es bereit ist.
#   ./muse.sh
#   MEM=0.36 ./muse.sh   anderer Anteil am GPU-Speicher
# Flags nach dem vLLM-Rezept fuer die RTX PRO 6000 (recipes.vllm.ai, Variante nvfp4).
set -euo pipefail
cd "$(dirname "$0")"
source config.sh

MEM=${MEM:-$MUSE_MEM}
label="mem$MEM"
if [ "$(docker inspect -f '{{.State.Running}} {{.Config.Labels.variant}}' muse 2>/dev/null)" = "true $label" ] &&
  curl -sf http://127.0.0.1:8001/health >/dev/null; then
  echo "Muse laeuft schon"
  exit 0
fi

# Die Gewichte liegen im Arbeitsspeicher: auf der 100-GB-Disk ist neben zwei vLLM-Images kein Platz.
# Nach einem Neustart des Servers werden sie neu geladen (19 GB).
MODELS=$MUSE_MODELS
fetch_model muse-nvfp4
fetch_model muse-dflash2
docker image inspect "$MUSE_IMAGE" >/dev/null 2>&1 || { echo "Lade Image (10 GB) ..."; docker pull -q "$MUSE_IMAGE"; }

docker rm -f muse >/dev/null 2>&1 || true
docker run -d --name muse "${DOCKER_LOG[@]}" --label variant="$label" --gpus all --ipc=host -p 127.0.0.1:8001:8000 \
  -v "$MODELS":/models:ro -v "$CACHE/muse":/cache \
  -e HF_HUB_OFFLINE=1 -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  "$MUSE_IMAGE" /models/muse-nvfp4 --served-model-name muse \
  --generation-config auto --max-model-len auto --tensor-parallel-size 1 --max-num-seqs 64 \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --speculative-config '{"method":"dflash","model":"/models/muse-dflash2","num_speculative_tokens":15}' \
  --gpu-memory-utilization "$MEM" >/dev/null

echo "Starte Muse ..."
for _ in $(seq 1 240); do
  if curl -sf http://127.0.0.1:8001/health >/dev/null; then
    docker logs muse 2>&1 | grep -oE 'Model loading took [0-9.]+ GiB|GPU KV cache size: [0-9,]+ tokens|Maximum concurrency for [0-9,]+ tokens[^:]*: [0-9.]+x' | sort -u || true
    echo "Muse bereit"
    exit 0
  fi
  [ "$(docker inspect -f '{{.State.Running}}' muse)" = true ] || break
  sleep 5
done
echo "FEHLER: Muse startet nicht. Letzte Logzeilen:"
docker logs --tail 60 muse 2>&1
exit 1
