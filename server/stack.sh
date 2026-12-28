#!/usr/bin/env bash
# Startet den ganzen Stack auf einer RTX PRO 6000: Embedding 4B, Reranker, OCR und Sprache zu Text.
# Gemma 4 nur mit GEMMA=1, die Suche braucht es nicht, und der Speicher ist bei den Personendaten besser angelegt.
# Passt nicht auf 100 GB Disk, deshalb vorher mit "gpu.ps1 up -DiskGB 200" mieten. GLiNER kommt aus Presidio dazu, siehe REZEPTE.md.
# Nacheinander, denn vLLM misst beim Start, wie viel Speicher noch frei ist.
#
# Ab Werk so, dass die Suche schnell bleibt, wenn alles zugleich arbeitet (gemessen, siehe REZEPTE.md):
#   MPS=1      Die Dienste rechnen gleichzeitig statt abwechselnd. Aus mit MPS= ./stack.sh
#   VORRANG=1  Embedding-Anfragen mit "priority": -1 kommen zuerst dran. Suchfragen so schicken.
#   Das Embedding laesst ausserdem allen anderen Diensten den Vortritt (MPS=nachrang), sonst bremst das Einlesen die Personendaten aus.
set -euo pipefail
cd "$(dirname "$0")"
source config.sh
export MPS=${MPS-1} VORRANG=${VORRANG-1}

if [ -n "$MPS" ]; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY"
  echo get_server_list | nvidia-cuda-mps-control >/dev/null 2>&1 || nvidia-cuda-mps-control -d -multiuser-server
fi

MPS=${MPS:+nachrang} STABLE=1 ./serve.sh nvfp4-4b
./rerank.sh nemotron
./ocr.sh
./stt.sh
if [ -n "${GEMMA:-}" ]; then ./llm.sh; fi
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
echo "STACK BEREIT"
