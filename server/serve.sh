#!/usr/bin/env bash
# Startet eine Variante auf 127.0.0.1:8000 und wartet, bis sie bereit ist.
#   ./serve.sh bf16 | fp8 | nvfp4 | nvfp4-ds
#   ./serve.sh nvfp4-4b         Qwen3-Embedding-4B, gut halb so gross. Seine Vektoren passen nicht zu denen vom 8B.
#   MEM=0.15 ./serve.sh ...     anderer Anteil am GPU-Speicher
#   STABLE=1 ./serve.sh nvfp4   gleiche Vektoren auch nach einem Neustart (fuer einen echten Index)
set -euo pipefail
cd "$(dirname "$0")"
source config.sh

variant=${1:?Variante fehlt: bf16, fp8, nvfp4, nvfp4-ds oder nvfp4-4b}
extra=()
mem=$EMB_MEM
case "$variant" in
  nvfp4-ds) model=$variant ;;
  bf16) model=$variant; mem=$EMB_MEM_GROSS ;;
  nvfp4) model=nvfp4; tokenizer=bf16 ;; # der eigene Tokenizer schneidet Texte bei 1024 Token ab
  nvfp4-4b) model=nvfp4-4b; tokenizer=nvfp4-ds; mem=$EMB_MEM_4B ;; # auch hier Schnitt bei 1024; 4B und 8B haben denselben Tokenizer
  fp8) model=bf16; mem=$EMB_MEM_GROSS; extra=(--quantization fp8_per_tensor) ;; # wird beim Laden aus dem Original erzeugt
  *) echo "Unbekannte Variante: $variant"; exit 1 ;;
esac
mem=${MEM:-$mem}
[ -z "${VORRANG:-}" ] || extra+=(--scheduling-policy priority)

# Laeuft genau diese Variante schon, nichts neu starten.
label="$variant-stable${STABLE:-0}-mem$mem${VORRANG:+-vorrang}${MPS:+-mps$MPS}"
if [ "$(docker inspect -f '{{.State.Running}} {{.Config.Labels.variant}}' emb 2>/dev/null)" = "true $label" ] &&
  curl -sf http://127.0.0.1:8000/health >/dev/null; then
  echo "$variant laeuft schon"
  exit 0
fi

set_vllm_env
fetch_model "$model"
fetch_model "${tokenizer:=$model}"
docker rm -f emb >/dev/null 2>&1 || true
docker run -d --name emb "${DOCKER_LOG[@]}" --label variant="$label" --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$MODELS":/models:ro -v "$CACHE":/cache "${vllm_env[@]}" "$IMAGE" \
  "/models/$model" --tokenizer "/models/$tokenizer" --served-model-name emb \
  --runner pooling --hf-overrides '{"is_matryoshka": true}' \
  --max-model-len 28672 --enable-chunked-prefill --max-num-batched-tokens 8192 \
  --no-enable-prefix-caching --gpu-memory-utilization "$mem" "${extra[@]}" >/dev/null

echo "Starte $variant ..."
for _ in $(seq 1 240); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then
    docker logs emb 2>&1 | grep -oE 'Model loading took [0-9.]+ GiB|Using [A-Za-z0-9]+ for [A-Za-z0-9 -]+' | sort -u || true
    [[ $variant != nvfp4* ]] || check_nvfp4_kernel emb
    echo "$variant bereit"
    exit 0
  fi
  [ "$(docker inspect -f '{{.State.Running}}' emb)" = true ] || break
  sleep 5
done
echo "FEHLER: $variant startet nicht. Letzte Logzeilen:"
docker logs --tail 60 emb 2>&1
exit 1
