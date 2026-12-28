#!/usr/bin/env bash
# Startet den ganzen Stack auf einer RTX PRO 6000: Embedding 4B, Reranker, OCR, Sprache zu Text und Gemma 4.
# Passt nicht auf 100 GB Disk, deshalb vorher mit "gpu.ps1 up -DiskGB 200" mieten. GLiNER kommt aus Presidio dazu, siehe REZEPTE.md.
# Nacheinander, denn vLLM misst beim Start, wie viel Speicher noch frei ist.
set -euo pipefail
cd "$(dirname "$0")"
source config.sh

STABLE=1 ./serve.sh nvfp4-4b
./rerank.sh nemotron
./ocr.sh
./stt.sh
./llm.sh
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
echo "STACK BEREIT"
