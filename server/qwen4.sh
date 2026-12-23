#!/usr/bin/env bash
# Startet Qwen4-35B-A3B in NVFP4 mit MTP auf 127.0.0.1:8002 und wartet, bis es bereit ist.
# Passt neben Muse, aber nicht neben Darkstar: Disk (45 GB Gewichte) und GPU-Speicher reichen nur fuer zwei Modelle.
# Flags nach dem vLLM-Rezept fuer die RTX PRO 6000 (recipes.vllm.ai, Variante nvfp4).
# Die N-Gramm-Tabelle (20 GB) legt vLLM selbst in den Arbeitsspeicher.
set -euo pipefail
cd "$(dirname "$0")"
source config.sh

fetch_model qwen4
docker rm -f qwen4 >/dev/null 2>&1 || true
docker run -d --name qwen4 "${DOCKER_LOG[@]}" --label variant="mem${MEM:-$QWEN4_MEM}" --gpus all --ipc=host \
  --ulimit memlock=-1 -p 127.0.0.1:8002:8000 -v "$MODELS":/models:ro -v "$CACHE/qwen4":/cache \
  -e HF_HUB_OFFLINE=1 -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  "$MUSE_IMAGE" /models/qwen4 --served-model-name qwen4 --trust-remote-code \
  --enable-prefix-caching --tensor-parallel-size 1 --max-model-len auto --disable-flashinfer-autotune \
  --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}' \
  --gpu-memory-utilization "${MEM:-$QWEN4_MEM}" >/dev/null

echo "Starte Qwen4 ..."
for _ in $(seq 1 240); do
  if curl -sf http://127.0.0.1:8002/health >/dev/null; then
    docker logs qwen4 2>&1 | grep -oE 'Model loading took [0-9.]+ GiB|GPU KV cache size: [0-9,]+ tokens|Maximum concurrency for [0-9,]+ tokens[^:]*: [0-9.]+x' | sort -u || true
    echo "Qwen4 bereit"
    exit 0
  fi
  [ "$(docker inspect -f '{{.State.Running}}' qwen4)" = true ] || break
  sleep 3
done
echo "FEHLER: Qwen4 startet nicht. Letzte Logzeilen:"
docker logs --tail 60 qwen4 2>&1
exit 1
